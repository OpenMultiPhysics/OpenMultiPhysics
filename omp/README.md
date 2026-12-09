# OpenMultiPhysics (`omp`)

A system builder and post-processor for multibody / multiphysics models, written in Rust,
with **all physics done by [Project Chrono](https://projectchrono.org)** (Chrono::Core,
Chrono::FEA, Chrono::Modal, Chrono::Multicore, Chrono::Vehicle and Chrono::Peridynamics, bundled
in `../chrono`) and steady-state acoustics by the wave based method (the WBM crate in `../wbm`).

You place 0D, 1D, 2D and 3D components on a 2D **model map**, wire their interfaces together, set
their attributes, and run a transient, static, modal, steady-state frequency-domain, or DC sweep study.
Electrical circuits (passives, power converters, motor drives, compact EKV v2.6 MOSFETs, Gummel–Poon
BJTs, analog/mixed-signal ICs, digital logic, saturable magnetics), magnetics (0D reluctance networks
and 2D/3D magnetic FEA), lumped thermal networks, gas dynamics /
combustion networks (engines, exhaust systems, gas turbines, detonation engines, with chemistry
from [Cantera](https://cantera.org)) and refrigeration / heat pump cycles (real refrigerants with
phase change from Cantera's pure fluids) are components of the same map and are co-simulated with the
mechanics. A built-in AI assistant and an MCP
server (`omp-mcp`) can build and run models for you. Results open in a separate **results view** with plots (time or FFT), frequency-response and
acoustic spectra, 3D animation, mode shapes and operating deflection shapes, and summary tables.

```
Rust GUI (egui)  ──►  model map / live 3D preview / model check / case & run setup
      │
      ▼
validate.rs: connection and model rules     geom/: unified 1D/2D/3D GeometryAssets, OCCT/SDF eval, sync
      │                                       fe/: meshers (single & multi-region), selection, electrostatics
      │
      ▼
assemble.rs: resolves the interface network into Chrono objects
      │  (C ABI)
      ▼
bridge/omp_chrono.cpp, omp_vehicle.cpp  ──►  ChSystemSMC / NSC, ChSystemMulticoreSMC / NSC,
      ChBody*, ChLinkMate*, ChLinkLock*, ChShaft*, all ChElement* types, ChFEModel*
      (multiphysics), ChModalAssembly, ChModalSolver*, ChHydraulicActuator2, Chrono::Vehicle
      models / JSON vehicles / terrains, frequency response from M, R, K and Cq
      │
      ▼
run.rs: study + additional analyses (wbm/link.rs → WBM hybrid FE–wave based solver)
      ▲
circuit/ (MNA circuit engine, EKV/BJT/logic, saturable magnetics, drives) · mag/ (0D MMNA, 2D/Axi/3D FEM)
thermal_net.rs (heat network) · gas/ (gas dynamics network, engines, combustion; bridge/omp_cantera.cpp ──► Cantera)
refrig/ (refrigerant loops: property tables from Cantera pure fluids, dynamic and quasi-steady solvers)
opt/ (parametric optimization, DOE, surrogates, PINNs, forward AD, Monte Carlo UQ)
mcp/ (tool layer for the assistant and omp-mcp)
```

## Building

```bash
scripts/build_chrono.sh          # once: Chrono core + modal + vehicle (+ vehicle models) into build/chrono
cargo build --release -p lbm --bin omp-lbm           # pure-Rust GPU CFD engine (wgpu + optional CUDA driver runtime)
cargo run --release -p lbm --bin omp-lbm -- --selftest   # run GPU kernel self-tests on all enumerated devices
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
cargo run --release -p omp --bin omp-mcp                         # MCP server on stdio (see "AI assistant and MCP")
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

The bundled Chrono sources carry fixes marked "OpenMultiPhysics fix": `ChFeeder` loads its
velocity terms at the contacts' state offsets and adds them (it used solver-descriptor offsets and
overwrote the contact gap terms, so feeders failed as soon as any joint was present), with a
`GetNumContactsSliding()` accessor on `ChContactContainerNSC`; and in Chrono::Peridynamics `ChPeridynamics::Setup` now sets the velocity-level state offset of the particles (without
it, smooth-contact forces on peridynamic particles were applied to the wrong coordinates), and
`ChNodePeri::ContactComputeQ` no longer writes a torque block for a 3-coordinate node.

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
`lib/` has one folder per library: `omp` (the C bridges), `lbm` (`omp-lbm`), `chrono`, `cantera` (with fmt, yaml-cpp, SUNDIALS, HDF5,
BLAS), `mkl` (oneMKL, Linux / Windows), `occt` (OpenCASCADE) and `runtime` (C++ / OpenMP runtimes, the rest).
Linux and macOS find them through relative rpaths; Windows has none, so the executables delay-load their DLLs and
`omp::platform::init()` puts every `lib/<folder>` on `PATH` first (the executables use the static C runtime, so the
package root has no DLL). `data/` holds the Chrono vehicle data and `data/cantera` (mechanisms). The packaged CLI is
smoke-tested with only the bundled libraries (`omp-cli list`, `omp-cli info --require-cantera --require-lbm`,
`omp-cli cfd-devices`; `info` prints the Chrono, Cantera, and `omp-lbm` status and paths). `scripts/package.sh` assembles the package locally after `scripts/fetch_chrono.sh` (or
`scripts/build_chrono.sh`) and `cargo build --profile dist -p omp --bins` (the `dist` profile: `opt-level = 3`, thin
LTO; `OMP_PROFILE=release` packages a development build instead). The data folders are found next to the
executable (`OMP_CHRONO_DATA` / `OMP_CANTERA_DATA` override them). The application icon is generated by
`scripts/make_icon.py` into `omp/assets/` (`icon.png` is the window icon, `omp.ico` is embedded into `omp.exe`,
macOS builds the `.icns` at package time).

## Workflow

| View | Purpose |
|---|---|
| **3D views** | Models, previews, thumbnails and results are drawn by a GPU rasterizer (exact occlusion, smooth shading; a z-buffered software rasterizer when there is no GPU path, or with `OMP_SOFTWARE_3D=1`), with labels, arrows and legends drawn on top. A preset selector at the top right of each view switches to ray-traced shadows (Enhanced) or progressive path tracing (Path traced): see [3D rendering](#3d-rendering). Floors and vehicle terrains are drawn (SCM soil with its ruts: tiles around the vehicle are sampled every frame and kept, so the animation shows the whole deformed patch up to the shown frame); the "ground" checkbox hides them. |
| **Model Map** | Component library (left; dimension → category tree, plus a separate **Vehicle** group), canvas and side panel (right). The panel shows the attribute editor of the selected item, or the model info (name, description, size), which is open by default and comes back with the **Model info** button right of the study type; close the panel with **✕** or by clicking an empty spot of the canvas. **Drag a library item onto the map** (or click it, then click the map). **Connecting:** drag from an interface (generous pick radius) or from the border of a box and release anywhere on another box — the line attaches where you drew it, on any side of either box; drop on an interface to choose that interface. In **🔗 Edit connections** mode, click a component and then another one (or drag between them): the line attaches to the facing sides of the two boxes (shortest line, kept facing when the boxes move). The interfaces are chosen automatically when the pair is clear (e.g. the next free end of a joint), otherwise a popup asks for them. Click a line to edit it in the attribute panel: the interface on each component (only compatible interfaces are offered), the sides it attaches to, bend points. **Tidy lines** attaches every line to facing sides. Drag an interface onto a side of its own box to move it; drag a box's bottom-right corner to resize it; right-click → Set image… to show your own PNG / JPEG in the box. Drag a line to add a bend point, double-click a bend point to remove it. Right-click for duplicate / delete / straighten / reset interfaces / notes. **⌘/Ctrl+Z** undo, **⌘/Ctrl+Shift+Z** or **⌘/Ctrl+Y** redo. The **🧊 3D preview** button opens the assembled model in 3D. |
| **Geometry Editor** | Shared 1D, 2D and 3D `GeometryAsset`s live at the project level and are authored in the detached **Geometry Editor** (top bar **Geometry** button or **Edit geometry…** in a component's property panel). **Step 1 (Setup):** build primitives, 2D sketches (`Line`, `Arc`, `Quad`, `Cubic`, `Spline`, NACA 4-digit airfoils), extrusions/revolutions, boolean `Union` / `Subtract` / `Intersect` / multi-region `Partition`, `Transform`, `Fillet` / `Chamfer` (when OpenCASCADE is available), and CAD/mesh imports (STEP / IGES / BREP, STL / OBJ, Gmsh / Abaqus / TetGen, CSV points, with embedded payloads and `[param]` expressions), then define named `Face`, `Line`, `Point` and `Volume` interfaces via topological/geometric selectors. **Step 2 (Optional meshing & node editing):** generate 1D/2D/3D meshes (including multi-region conforming meshes) only when enabled or required by a meshed consumer (e.g. FE parts), inspect quality diagnostics, and add/remove nodes directly on any interface (`NodeOverride`s persist across remeshes). Components bind a `GeometryAsset` independently of physics attributes so coupled solvers share one exact geometry. |
| **Model check** | Validation rules run while you edit: issues are badges on the map and listed in the bottom panel; a connection that would create an error is refused with the reason. Runs are blocked while errors remain. |
| **Example Library** | 216 examples, chosen in two tiers — physics group (Acoustics, CFD, Chemistry, Electrical, Fluids & combustion, Mechanics, Thermal; derived from the components, so a model belongs to every physics it simulates) then problem type (topic), picked from a menu (the ☰ button shows the current selection and lists *All* and the problem types of the chosen physics in alphabetical order with their example counts; the ✕ button next to it clears the filter) — with 3D thumbnails (model-map sketches for 0D models). By topic: 86 mechanics and finite element examples, mostly interfaces of Project Chrono demos (topics *Power-train*, *Mechanisms*, *Modal*, *FEA beams / shells / solids*, *Joints*, *Springs*, *Contact*, *Peridynamics*, *Vehicle*, *Frequency response*, *Thermo-elastic*, *Electrostatics*), 4 *Applications* (the *Nami scooter* interface of `keonjoe/Nami-Simulator` — case parameters `rider_kg`, `speed_kph`, `bump_type`, `bump_h`, `bump_len` — plus a wind-turbine drivetrain, an elevator hoist and a washing-machine spin cycle), 5 *Robotics* (two-link arm with PD control and gravity compensation, SCARA, six-axis arm with PMSM joint drives and a delta robot, all pick and place, and a differential-drive robot with PMSM wheel drives), 27 *Electrical circuits* / *Electrical drives* (15 + 12), 8 *Heat transfer*, 1 battery thermal-runaway propagation example (circuit-level, topic *Reactive heat transfer*), 20 gas examples (*Gas dynamics* 4, *Combustion* 1, *Exhaust acoustics* 2, *Engines* 8, *Propulsion* 5), 6 *Refrigeration*, 14 *CFD* (*Flow past bodies*, *Fluid–structure interaction*, *Convective heat transfer*, *Reactive heat transfer*, *Propellers and rotors*), 8 *Chemistry (Cantera)* and 37 *Acoustics (WBM)*; searchable and grouped by topic. |
| **AI Assistant** | The **🤖 Assistant** toolbar button opens a chat window with a language model of your choice that edits, runs and explains the open model; its **ⓘ Info** tab shows how to connect external MCP clients. See [AI assistant and MCP](#ai-assistant-and-mcp). |
| **Help** | Every attribute and Run Setup field has an ⓘ info icon (meaning, formula, Chrono class / method). **📖 Component documentation** in the attribute editor opens the reference page of the component; Help → Documentation opens the manual with the full component reference. |
| **Case Setup** | Parametric cases, optimization setup and Monte Carlo UQ (`Cases`, `Optimization`, and `Monte Carlo` sub-tabs). Click `[ ]` (or `▾`) next to any numeric or vector attribute to turn it into a case parameter `[name]` or promote it directly to a `DesignVar` or `UncertainVar`; each column in `Cases` is a case. Active cases run in parallel: up to the smaller of the number of cases and the number of cores run at once, the others wait in line in column order (with a fixed *Threads* value in Run Setup, up to cores / threads cases run at once), and an automatic OpenMP thread count is shared among the running cases. Models with a CFD domain run their cases one after another when they share one compute device; with two or more GPUs (`omp-cli cfd-devices` lists them) the cases run at the same time instead, as many as the GPUs hold lattices (80 % of each GPU's memory over the largest lattice, at least one per GPU), and each case's domains that leave *Compute device* at -1 get the GPU with the smallest share of its memory taken when the case starts (a device named in a domain is never changed; the log of the first case says how the cases are spread). `OMP_CFD_DEVICES=0,1` lists the device ids to use (default: the GPUs with at least half the memory of the largest). The environment variable `OMP_MAX_PARALLEL_CASES=N` sets the limit instead (1 = serial). The application, `omp-cli` and the assistant use the same plan, and the log of the first case starts with it (cases at a time, OpenMP threads each, CFD devices). Frequency sweeps (steady-state studies, WBM acoustics) split their frequencies into chunks of the threads a case may use: all cores for a case that runs alone, its share of them when cases run at the same time. While the `omp-lbm` helper of a case starts (GPU shader/kernel initialization, lattice allocation), the other cases can assemble their models. A case that fails is reported as an error and the others continue; cases still waiting when a run is cancelled end as stopped. The wall time shown for each case includes the contention of the cases running beside it, and with an automatic thread count a case can differ from a serial run in the last digits (it gets fewer OpenMP threads). `omp-cli run` and `omp-cli audio` run their cases in parallel too and print the results in case order (the log lines appear while the cases run, tagged with the case name). A parameter field also accepts an expression of the parameters (`-speed_kph/3.6`, `if(eq(shape, 1), 0.2, -5)`: `+ - * / ^`, `pi`, `sqrt abs sin cos tan atan atan2 exp ln min max pow eq lt gt if`), and a vector attribute three of them separated by `;`. |
| **Run Setup** | Three sections. **Study settings**: study type (transient / static / modal / steady state (frequency domain) / DC sweep) with its time range and step, number of modes, damped modes, frequency sweep (range, number of points, linear or logarithmic, structural loss factor), static pre-load, and DC sweep source/attribute grid (plus optional nested secondary parameter family). Numbers can be typed in scientific notation (`1e-6`, `2.5×10^3`); the Chrono time step and output interval must be at least 1e-8 s (the circuit engine's step floor is `1e-15 s`). **Integrator & solver settings**: Chrono integrator (Euler implicit linearized, Euler implicit, HHT, Newmark), solver (SparseQR, SparseLU, Pardiso MKL / Apple Accelerate, MUMPS, ADMM, Barzilai-Borwein, APGD, PSOR), Chrono::Multicore (Auto / On / Off, with the system the model will run on) and OpenMP threads. **Global physics settings**: gravity, contact method and SMC contact model, collision envelope and margin. |
| **Results** | Channel tree per component; plots grouped by unit (time histories or FFT), cases overlaid; 3D animation colored by a quantity chosen in the tree that lists only what the result contains — displacement, von Mises stress, temperature, or the named scalar field (e.g. *electric potential [V]*) — (selectable colormap, smooth shading, follow camera for vehicles) with **force and moment vectors** at every joint and contact (auto-scaled, scale factor, full vector or x / y / z component); mode table and mode-shape animation; acoustic spectra; **3D field viewer** (Fields tab); **flow view** of gas networks (Flow tab); **audio clips** of acoustic results (Audio tab); **Design Space** explorer (`RTab::DesignSpace`: Convergence, Pareto Front, Parallel Coords, Pair Matrix, Sensitivity, Response Surface, Monte Carlo); the left tree follows the open tab (channels for plots, spectra for the Spectra tab, field / quantity / frequency / slices for Fields, mode table, color quantity / component / frequency, colormap, range, deformation, display toggles and vectors for the animation; the 3D views themselves keep only play / pause, timeline / frequency / phase scrubbing and camera controls); summary with metrics; log; CSV export. **Number format:** every number on screen (tooltips, read-outs, legends, tables, tick labels) has at most two decimals (1.23, 1234.57); values below 0.01 and from 1e5 use scientific notation with a two-digit fraction (3.4e-3, 1.23e5), so small values do not show as 0; times show in s, ms, µs or ns and lengths in m, mm, µm or nm, whichever keeps the number readable (12.5 ms). **Export…** (in the bar of every animated view) writes PNG frames, a GIF (written by the program, no ffmpeg needed) or an MP4 (needs ffmpeg, bundled in `lib/ffmpeg`; H.264 from the platform encoder — VideoToolbox, Media Foundation, VAAPI / NVENC — otherwise MPEG-4 part 2, which is what Linux packages usually write, because the bundled LGPL build has no libx264); the harmonic-response, field-phase and mode-shape animations, which repeat one cycle, export **one cycle in N images** (4 to 360). These screen-capture exports grab the viewer window frame by frame; **Render export…** in the same menu renders at any size with any preset instead (see [3D rendering](#3d-rendering)). The software 3D renderer smooths the edges of surfaces and spheres (where the component, depth or color jumps between neighboring pixels, the pixel is sampled again at 2 × 2 positions; picking and the lines are unaffected). |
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
| Any result channel → an input of the heat, circuit or refrigerant domain | *PID Controller* (`ctl_pid`): no interfaces, it names the measured channel and the driven input in its attributes (see *Control blocks*) | — |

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

## Chrono::Multicore

Models of many contacting rigid bodies (granular material, mixers, bins) run on
**ChSystemMulticoreSMC / NSC**: parallel broad- and narrow-phase collision detection and an
iterative solver. Run Setup → *Multicore*: **Auto** (default) uses it for transient models made
only of bodies, floors, granular material, kinematic joints, speed motors and probes with at least
64 colliding bodies; **On** forces it (the model check refuses other components); **Off** never
uses it. The standard ChSystem is OpenMP-parallel too (FEA element loops, collision); *Threads* = 0
uses all cores for it, and about one thread per 1250 bodies for Chrono::Multicore (thread
synchronization dominates on small models). The **Granular Material** component fills a box with
spheres (each a ChBody) in an optional walled bin and reports bed height, speeds and kinetic
energy; the *Granular settling* example (after Chrono's `btest_MCORE_settling`, ~1200 spheres)
runs about 50× faster on Chrono::Multicore than on ChSystemSMC.
Contact forces per body on Chrono::Multicore: SMC fills them during the step; with NSC they are computed
from the contact impulses once per output sample (`CalculateContactForces`), so body and floor contact
forces and torques are reported with both methods.

Bodies that cannot move (fixed bodies, and bodies welded to them through chains of fixed joints or fully
fixed supports) do not collide with each other: they share collision family 14 (that of Chrono::Vehicle's
rigid terrain), which does not collide with itself. Overlapping immobile parts (bin walls meeting at a
corner, a dome welded onto the floor) no longer produce contact forces that act on nothing; moving bodies
still collide with them.

## Finite element parts

**FE Line / Shell / Solid Parts** expose every element type of Chrono::FEA:

| Part | Elements |
|---|---|
| Line | `ChElementBeamEuler`, `ChElementBeamIGA` (B-spline order), `ChElementBeamTaperedTimoshenko`, `ChElementBeamTaperedTimoshenkoFPM`, `ChElementBeamANCF_3243`, `ChElementBeamANCF_3333`, `ChElementCableANCF`, `ChElementBar`, `ChElementSpring` |
| Shell | `ChElementShellReissner4`, `ChElementShellANCF_3423`, `ChElementShellANCF_3443`, `ChElementShellANCF_3833`, `ChElementShellBST`; isotropic or orthotropic Reissner / Kirchhoff / ANCF materials |
| Solid | `ChElementTetraCorot_4`, `ChElementTetraCorot_10`, `ChElementHexaCorot_8`, `ChElementHexaCorot_20`, `ChElementHexaANCF_3813`, `ChElementHexaANCF_3813_9`, `ChElementHexaANCF_3843`, `ChElementTetraCorot_4_P` (scalar heat conduction / electrostatics); multiphysics thermal, thermo-elastic and Neo-Hookean (`ChFEModel*` with `ChFieldElementTetrahedron4` / `Hexahedron8`) |

* **Geometry (Step 1)**: primitives (1D line, arc, polyline, helix, spline, CSV points; 2D rectangle, circle, ellipse, polygon, regular polygon, NACA 4-digit airfoil, Bezier/spline sketch; 3D box, sphere, cylinder, cone, torus, ellipsoid, extrude, revolve) combined with `Union` / `Subtract` / `Intersect` / multi-region `Partition`, `Transform`, `Fillet` / `Chamfer` (OpenCASCADE), imported closed STL / OBJ surfaces (CAD exports, usable in booleans),
  imported shell surfaces, point files, ready volume meshes (Gmsh `.msh` v2/v4, Abaqus
  `.inp`, TetGen `.node/.ele`), and CAD files (STEP / IGES / BREP, evaluated by
  OpenCASCADE when available with pure-Rust SDF/CSG fallback; also usable for rigid bodies, peridynamics, CFD and WBM). Imported bytes are embedded in the asset for portability.
* **Meshing (Step 2, optional per asset)**: enabled when needed by FE or multi-region consumers; element type and order (quadratic elements get mid-edge nodes projected onto the
  geometry), element size, minimum size and growth rate. Tetrahedra and triangles come from a
  Kuhn lattice refined by Rivara longest-edge bisection towards the boundary, and multi-region assets produce conforming shared nodes and facets across internal region boundaries. Tetrahedral meshes
  are fitted to the surface by isosurface stuffing (lattice vertices near the surface move onto
  it, the elements crossing it are cut along it), so every boundary node lies on the exact CSG
  surface; sharp edges and corners are recovered (no boundary face spans two faces of the solid,
  so the faces of a bore, a fillet or a flat face are exactly those whose nodes lie on it) and
  the elements are smoothed; quadratic mid nodes of boundary edges lie on the surface (on the
  edge curve along an edge of the solid). Shell meshes are fitted to the outline the same way in
  the plane (nodes on circles, ellipses, sides and fillets, corners kept, quad mid-side nodes on
  the outline). Hexahedra are
  a uniform grid core with one layer of hexahedra between it and the surface: cells well inside form the core, each core
  boundary face gets a hexahedron out to the surface, every surface patch (face of a primitive, edge, corner) is
  recognised so that sharp edges and corners of the solid, convex and concave, straight and curved, become element
  edges and nodes, boundary nodes lie on their patch, edge curve or corner, and a shape-quality relaxation
  (Escobar et al. 2003, with a size term) untangles and smooths the elements. Where a patch would otherwise touch the
  mesh with a single face at an edge or over a large angle at a corner, one **extra element layer** under that patch
  adds a strip of faces along its boundary (about 10–50 % more elements on curved parts). Guarantees on a test set of 38 meshes of 14 solids (checked with a standalone driver, not part of this build): no inverted or flat
  element, corner scaled Jacobian ≥ 0.15 (smallest 0.08, a concave round of 2.5 elements radius), boundary nodes on the surface, no face
  across a sharp edge on every resolved case, identical meshes in every run; 584 k elements in a few seconds. **Limits:** geometry thinner than about two
  element sizes has no core and is refused with the reason (use tetrahedra or a smaller size); features smaller than about two element sizes
  (a thin ligament, a round of one or two elements) fall back to free surface nodes, which gives valid elements and a reported
  jagged boundary; an imported surface (STEP / STL / OBJ) is one patch to the hexahedral mesher, so its sharp edges are not captured yet
  (the surface patches of imported solids serve selections only); graded hexahedra are not offered (the size is uniform). Single boxes / rectangles get exact structured meshes. Line meshes
  put the nodes (and the mid nodes of 3-node elements) of arcs and helices exactly on the curve.
* **Boundary quality**: tetrahedral meshes are checked for a **jagged boundary** — boundary faces
  far from the true surface (curvature too strong for the element size) and parts of the surface
  with no mesh boundary near them (holes or gaps narrower than the elements, which the lattice
  misses). The mesher refines towards the boundary automatically (minimum size halved, up to
  three times) until the boundary follows the geometry; boundary faces that still cut across a
  sharp edge count too. What cannot be resolved is reported in the Geometry Editor, the run log
  and the model check, with a suggested element size (hexahedra are uniform: reduce the size or
  use tetrahedra).
* **Shells**: unstructured meshes of curved outlines are quad-dominant: triangles are paired into
  quadrilaterals (this removed the membrane / shear locking of Reissner shells on curved edges, e.g. a
  clamped circular plate). **BST shells** (`ChElementShellBST`, Kirchhoff triangles with translational nodes
  only) recover the curvature exactly for any constant curvature on any mesh. Boundary edges are free to rotate
  (simply supported) unless a fixed support with fixed rotations clamps them. Their structured triangle meshes are
  split along parallel diagonals: alternating ("union jack") diagonals have soft bending modes for this
  element. A simply supported square plate then deflects 1.011 / 1.002 / 1.000 × the plate-theory value at
  a/12.5, a/25 and a/50. Large shell and solid
  models solve fast with the default solver, also with redundant constraints (e.g. a support applied
  twice); unsupported motions make it fall back to sparse QR on small models and stop with an error above
  6000 unknowns; both name the free motion in the run log.
* **Interfaces and connection areas**: defined in the Geometry Editor (Step 1 topological/geometric selectors: `CadFace`, `CadEdge`, `CadVertex`, `Tangent`, `TangentEdge`, `Plane`, `Box`, `Sphere`, `Nearest`, `Region`, `All`, or **surface patches** of imported solids; plus optional Step 2 node-level add/remove overrides directly on the mesh). Each interface projects onto bound components on the model map. Loads and
  surface couplings act on the boundary faces of the area. The mesher knows the surface patch of
  every boundary face (a face, side or cap of a CSG primitive; a side, arc or circle of a shell
  outline), so a brush or a box / sphere selects whole faces of the patches it covers: a face
  belongs to the area if its patch is hit (a brush: the patches its points lie on; a box / sphere:
  the patches of the faces it contains entirely) and its centre is inside the brush, box or sphere.
  A generous brush on a bore therefore selects exactly the bore and no thin face of the plate
  next to it; the area nodes are the nodes of those faces. On shells this applies to selections
  along the outline (supports on an edge). A sphere about the centre of a hole must still reach
  the whole bore (its radius at least √(r² + (t/2)²)) to select all of it.
* **Surface patches of imported solids** (`omp/src/fe/patch.rs`): an imported surface is split into patches that areas, loads and
  boundary conditions refer to as a whole. STEP / IGES / BREP files give one patch per B-rep face (the face ids of the import);
  an OBJ with groups (`g` / `o` lines) or an STL with several `solid` blocks gives one patch per group, in file order; an OBJ or
  STL without groups is cut into smooth regions: neighbouring triangles belong together while the angle between their normals stays
  below the **crease angle** (the shape's `crease` setting, *patch crease°* in the editor, default 30°; compared neighbour to
  neighbour, so a tessellated cylinder or a fine fillet is one patch and a sharp edge separates two). Regions below 0.2 % of
  the area (slivers, stray triangles) merge into the neighbour with the longest shared boundary; the patches are numbered by
  decreasing area, so the numbering does not depend on the order of the file. Each gets a name such as `face 3 (cylinder)` and a
  surface label (plane, cylinder, cone, sphere, other; only a label). In the Geometry Editor, the pick mode **Surface patch** (next to
  *Tangent chain* and *Edge chain*) selects the whole patch under the cursor, and the *Surface patches* list shows them.
* **Contact**: per part, a contact surface of boundary faces (`ChContactSurfaceMesh`, mesh–mesh
  contact, also for multiphysics parts), a node cloud (`ChContactSurfaceNodeCloud`) or beam /
  cable segments (`ChContactSurfaceSegmentSet`), with SMC contact material; rigid mesh bodies
  collide with their triangle surface.
* **Materials and FEM-specific conditions**: Rayleigh α / β damping of `ChContinuumElastic`,
  Rayleigh beam sections (rotary inertia), lumped Cosserat plasticity of IGA beams
  (`ChPlasticityCosseratLumped`), finite-strain J2 / Drucker-Prager (cap) plasticity of
  `ChElementHexaANCF_3813_9`; node-to-face ties between non-matching meshes (`ChLinkNodeFace`),
  slope clamps for ANCF nodes (`ChLinkNodeSlopeFrame`; a translation-only Fixed Support pins an
  ANCF node, a full one clamps it), IGA beam sleeves (`ChLinkBeamIGAFrame`).
  `ChContinuumPlasticVonMises` / `ChContinuumDruckerPrager` are not offered on their own: no
  Chrono element uses them (plasticity lives in the elements and sections above).
* **Electrostatics and electro-quasistatics** (FE Solid, physics *Scalar field: electrostatics (Tetra 4_P)*; numerical core `omp/src/fe/electro.rs`). The part solves −∇·(ε∇V) = ρ for the potential V
  (E = −∇V) with the permittivity `eps` (ε = ε_r·ε0, ε0 = 8.854e-12 F/m) and the conductivity `sigma` (S/m, 0 = perfect
  insulator) of the part; the part needs at least one electrode. Boundary conditions and materials are components wired to
  connection areas of the part:

  | Component | What it does |
  |---|---|
  | Electrode (Electric Potential) (`voltage_bc`) | Imposes the potential V(t) (V) on the area. With its `pin` interface wired to a circuit node, V is ignored: the electrode takes the voltage of that node (reference: the circuit's ground) and the part acts on the circuit (see below). Channels: potential (mean), charge Q, current into the part, conduction current (conducting parts), self and mutual capacitances. |
  | Space Charge (`space_charge`) | Injected volume charge density ρ(t) (C/m³) in a volume area (a region of the part, not only its surface). Channels: applied and effective density, total charge. |
  | Surface Charge (`surface_charge`) | Injected surface charge density σ_s(t) (C/m²) on the faces of an area (D·n = σ_s). Same channels. |
  | Dielectric Region (`dielectric_region`) | Permittivity and conductivity of the elements of a volume area, replacing the part's values: layered insulation, inserts, a dielectric in air. |

  The solve mode follows from the element materials and is written to the log. **Electrostatic**: σ = 0 everywhere, the field
  follows the electrodes and the charges instantly (Poisson). **Uniform τ**: σ/ε is the same in every element, so the injected
  charge relaxes everywhere with the single time τ = ε/σ (leaky dielectric; ρ is read as injected charge, h(t) of the design
  note, and the electrodes carry a conduction current G·V besides the displacement current). **Conductive**: σ/ε differs
  between regions (`ChContinuumConductiveDielectric`), so charge also builds up at the interfaces (Maxwell–Wagner
  relaxation); a Static study then gives the DC conduction field. Static studies of a conducting part show the relaxed state
  (the space charge has decayed); a transient run starts from the consistent electrostatic field. The finite elements are
  linear tetrahedra (P1), whose discrete energy and capacitance are an upper bound of the exact ones; the electrode charge
  is the residual of the electrode rows, so the charges balance the injected charge to round-off. Channels of the part:
  stored energy W, electric field |E| max and mean (per element |E| is also stored with every result frame and shown as the field *electric field |E|* in the 3D view), the total free
  charge, and for conducting parts the Joule power and, with two electrodes, the capacitance C and conductance G
  (mode *Uniform τ*: also τ).

  *Circuit coupling.* An Electrode with its `pin` wired reduces the part to a port: between each pair of electrodes the
  capacitance −C_jk in parallel with a leakage conductance (C ∥ G; exact for *Electrostatic* and *Uniform τ* parts, an
  approximation for *Conductive* ones, which have more internal time constants), plus a current source for a time-varying
  space charge. Electrodes without a pin keep V(t) as an ideal source to ground. The circuit advances first in each step
  and the field is then solved with the new node voltages, so there is no lag and nothing is iterated; the AC analysis
  uses the same branches.

  *Caveats.* (1) Only the meshed volume carries field: the outside of the part behaves as ε = 0, so without the surrounding
  air in the mesh there is no fringing field and the capacitance is that of the meshed dielectric alone (mesh the air as a
  part of the solid, with the conductors as cut-outs, when fringing matters). (2) |E| max does not converge with mesh
  refinement at sharp electrode edges and re-entrant corners, where the exact field is singular; use |E| mean, the charge or the
  capacitance, which do converge. (3) The field equation is first order in time, so when a model has an electrostatics part
  a Transient study set to HHT or Newmark uses the linearized Euler integrator instead (the log says so); Modal and Frequency
  studies do not solve the field (the model check warns). Example *Electrostatics (Tetra 4_P)* (topic *Electrostatics*,
  after the Chrono demo `demo_FEA_electrostatics`): electrodes on a dielectric block with a hole, in three cases (Laplace, space
  charge, two materials with Maxwell–Wagner relaxation τ = 0.25 s); validation: `tests/electrostatics_parallel_plate.rs`, `electrostatics_plate_capacitance.rs`,
  `electrostatics_coax_capacitance.rs`, `electrostatics_two_material_relaxation.rs`, `electrostatics_rc_circuit.rs`.
* **Model reduction**: optional Craig-Bampton / Herting reduction with Chrono::Modal
  (`ChModalAssembly`), keeping the connection-area nodes as boundary nodes.

## Peridynamics

The **Peridynamic Solid / Liquid** component (Chrono::Peridynamics) fills the bound 3D Geometry Asset with
particles bonded within a horizon: bond-based (`ChMatterPeriBB`, implicit `ChMatterPeriBBimplicit`),
state-based linear elastic (`ChMatterPeriLinearElastic`), spring (`ChMatterPeriSprings`, breakable)
and liquid (`ChMatterPeriLiquid`) matter. Bonds break beyond a critical stretch (fracture; channels
for bond counts, broken-bond fraction and particle speeds); surface particles collide with bodies,
floors and FE parts. A Fixed Support wired to a projected interface (or the component's `region` interface) clamps the particles inside that region. The gravity of the Run
Setup acts on the particles unless the component's **Gravity (self weight)** attribute is off.

## More Chrono classes

Besides the joints, springs, motors and power-train elements listed in the library, the
lock-formulation links `ChLinkLockBrake` (joint brake), `ChLinkLockClearance` (revolute joint with
clearance), `ChLinkLockLinActuator`, `ChLinkLockPointSpline` and `ChLinkLockTrajectory`, the
driveline motors `ChLinkMotorRotationDriveline` / `ChLinkMotorLinearDriveline` (coupled to 1D
shafts), `ChParticleCloud`, `ChLoadBodyInertia`, `ChLoadHydrodynamics` (added mass) and the plastic /
mate bushings are components. `ChFeeder` is not offered: it only works with NSC contact, while
OpenMultiPhysics uses SMC (use a Conveyor).

*Spinning top* example: a steel disc (r = 4 cm, 0.39 kg, center of mass 4 cm above a 3 mm ball tip) spun
at 120 rad/s and tilted 15° on a floor with friction; it precesses at 4.2 → 5.5 rad/s as air drag slows the
spin, within 5 % of Ω = m·g·l/(I3·ω3), and falls over once the spin drops below the sleeping limit
√(4·I1·m·g·l)/I3 = 70 rad/s (about 5 s).

Attribute notes: the *Hydraulic Actuator* has the piston and rod diameters `piston_d` / `rod_d`
(areas A1 = π·D²/4, A2 = π·(D² − d²)/4) and a working initial load `f0` (the piston-side pressure is
set so that p1·A1 − p2·A2 = f0, e.g. the weight it holds); the *Universal Joint* has `axis_b`, the
direction of B's shaft for an angled Cardan joint (0 0 0: perpendicular cross arms); the rigid *Body*
group of its contact attributes is labelled *Contact* (it applies to the SMC and NSC methods alike).

## Electrical circuits, power electronics and drives

Components of kind `el_*` (library folder *Electrical circuits, power electronics, drives*) are
simulated by a pure-Rust circuit engine (`omp/src/circuit/`), co-simulated with Chrono:

* **Engine** (`engine.rs`, `linalg.rs`): modified nodal analysis (node voltages plus branch currents of voltage
  sources, inductor windings, controlled sources, transformers, meters, and magnetics Thevenin ports),
  time integration with one set of companion coefficients for every dynamic element (capacitors,
  inductors, saturable inductors, solenoids, coupled windings, machine windings): TR-BDF2 (default,
  second order, L-stable), trapezoidal, variable-step BDF2 (Gear-2) or backward Euler. After a
  switching event or a source discontinuity the state derivatives are re-initialized for the new
  topology and the step is taken as a TR-BDF2 step, so the restart is second order too (a
  backward-Euler restart dissipates numerical energy in switching converters). The step is fixed or
  adaptive (local truncation error control of capacitor voltages and inductor currents, step
  rejection) and always ends on the output instant, the controller sampling instants, PWM edges,
  dead-time ends and source edges; diode, transistor-channel and comparator commutations are located
  by interpolating the controlling quantity and repeating the step up to the crossing, so switching
  is not quantized to the step grid. Newton non-convergence triggers state-snapshot rollback and
  step-halving (`step_halving = true`) down to `MIN_CIRCUIT_STEP = 1e-15 s`. Ideal / piecewise-linear
  switches and diodes whose on / off states are iterated until consistent with the solution (PESLite
  style) work alongside full Newton–Raphson with SPICE `pnjlim` junction limiting for Shockley
  diodes, EKV v2.6 MOSFETs, Gummel–Poon BJTs, and saturable magnetics. Both real and complex MNA
  solvers automatically switch from dense LU to `faer` CSC sparse LU (`SymbolicLu` + `Lu`, caching
  the symbolic pattern) when the unknown count meets or exceeds `sparse_threshold` (default `40`).
  In `dc_op` (`continuation = true`), failed direct Newton iterations automatically fall back through
  Gmin stepping → source stepping → pseudo-transient continuation.
* **Elements**: resistor, capacitor, inductor, coupled inductors, transformer (leakage / magnetizing)
  and ideal transformer, saturable inductor (`el_saturable_inductor`), solenoid actuator (`el_solenoid`),
  DC / sine / pulse / PWM / `FnSpec` voltage and current sources, the four controlled sources, diode
  (`el_diode`: piecewise-linear or temperature-coupled exponential Shockley), ideal switch, power
  MOSFET and IGBT, 4-pin EKV v2.6 NMOS/PMOS (`el_nmos`, `el_pmos`), Gummel–Poon NPN/PNP BJTs
  (`el_npn`, `el_pnp`), analog/mixed-signal and digital ICs (`el_opamp`, `el_comparator`,
  `el_schmitt`, `el_gate`, `el_dff`, `el_dlatch`, `el_clock`, `el_pattern`, `el_adc`, `el_dac`),
  half bridge, H-bridge and three-phase inverter, DC motor, PMSM, induction motor, FOC / V/Hz /
  DC-drive controllers, voltmeter, ammeter, impedance probe, and five energy / transducer elements
  (below). Wiring: pins (red) → circuit nodes, the node of an Electrical Ground is 0 V; signal
  interfaces (grey) join controllers, converters, machines, ADCs/DACs, and sensors.
* **Semiconductors, transistors & `omp-device/v1` import** (`devices.rs`, `semi.rs`):
  * *Power devices* (`el_mosfet`, `el_igbt`, `el_diode`): `R_ds,on(Tj)` or `V_ce0(Tj) + r_ce·i`,
    body / free-wheeling diode `V_f + r_d·i`, switching energies `E_on`, `E_off`, `E_rr` scaled with
    current, blocking voltage and temperature, a Foster junction-to-case impedance plus a heat-sink
    stage (junction temperature with feedback), conduction curves linearized by least squares, and
    generic built-in presets (order-of-magnitude values from open sources, cited in the code; not manufacturer data). Channels:
    `V_ds`, current, `Tj`, conduction loss, average switching / total loss, energies; converters add
    totals. `el_diode` also offers a temperature-coupled exponential **Shockley** model with series
    resistance `rs`, junction capacitance `cj0` (`vj`, `m`), transit time `tt`, `eg`, and `xti`.
  * *Compact transistors* (`el_nmos`, `el_pmos`, `el_npn`, `el_pnp`): `el_nmos` and `el_pmos`
    implement a 4-terminal enhancement MOSFET (`d`, `g`, `s`, `b`, `heat`) using the charge-conserving
    EKV v2.6 formulation (smooth subthreshold, moderate, and strong inversion, body effect, DIBL,
    velocity saturation, vertical-field mobility degradation, Ward–Dutton channel charge partition,
    overlap and body-diode junction capacitances, and Foster self-heating), with generic
    presets (*Generic 180 nm*, *Generic 65 nm*, *Generic 1 µm Analog*). `el_npn` and `el_pnp`
    implement a 3-terminal BJT (`c`, `b`, `e`, `heat`) with Gummel–Poon / Ebers–Moll transport
    currents, Early (`vaf`, `var`) and Kirk (`ikf`) high-injection effects, ohmic `R_B`/`R_C`/`R_E`,
    depletion and transit charges (`cje`, `cjc`, `tf`, `tr`), temperature scaling (`eg`, `xti`, `xtb`),
    and generic presets from open sources, cited in the code (*Generic Small-Signal*, *Generic Fast-Switch*).
  * *Open JSON import (`omp-device/v1`) & optional `scripts/import_tdb.py`*: `el_nmos`,
    `el_pmos`, `el_npn`, and `el_pnp` accept an inline `device_json` payload adhering to the open
    `omp-device/v1` JSON schema (`devices.rs::import_device_json` also supports `mosfet`, `igbt`,
    `diode`, `ideal`, `logic_mosfet`, `nmos`, `pmos`, `bjt`, `npn`, `pnp`, `conduction_points`,
    `conduction_points_hot`, `losses` / `e_*_points`, and multi-stage Foster `thermal` networks).
    Users who export local JSON data from `transistordatabase` can optionally convert it with the
    standalone standard-library Python utility `scripts/import_tdb.py` (unbundled, zero GPL code in
    `omp`).
* **Analog, digital & mixed-signal cells** (`logic.rs`, `stdcells.rs`):
  * *Analog ICs*: `el_opamp` (single-pole slew-rate-limited macromodel with `a0`, `gbw`, `sr`, `rin`,
    `cin`, `rout`, `vos`, `vdrop`, supply rails, `iq`, and self-heating), `el_comparator` (hysteresis,
    `tpd`, `vos`, push-pull or open-drain output), `el_schmitt` (inverting/non-inverting Schmitt
    trigger with `vtp_frac` and `vtn_frac`).
  * *Digital & mixed-signal*: `el_gate` (`NOT`, `BUF`, `AND`, `NAND`, `OR`, `NOR`, `XOR`, `XNOR`,
    `MUX2`, `TRI` with 2–4 inputs, `vil_frac`/`vih_frac` defaults `0.3`/`0.7` via `logic_vil_frac`/
    `logic_vih_frac`, asymmetric `tp_lh`/`tp_hl`, `rout_p`/`rout_n`, `cin`/`cout`, real `vdd`/`vss`
    pins or internal nominal rails defaulting to `logic_vdd_default = 1.8 V`), `el_dff` (edge-triggered
    with async/sync reset, async set, `q`/`qn`, setup/hold timing violation detection and `timing
    violations` metric), `el_dlatch` (level-sensitive D latch), `el_clock` (configurable duty, rise/fall
    ramps, optional `jitter_rms`), `el_pattern` (1–8-bit binary/hex/decimal word sequences), `el_adc`
    and `el_dac` (N-bit converters with pin bus `b0..b7` and signal port `sig_out`/`sig_in`).
  * *Standard-cell subassemblies* (`stdcells.rs`): built-in `SubDef` templates `cmos_inv`,
    `cmos_nand2`, `cmos_nor2`, `cmos_tg`, `cmos_sram6t`, `cmos_dff`, `cmos_ha`, and `cmos_fa`.
* **Saturable magnetics in circuits** (`semi.rs`):
  * *Saturable Inductor* (`el_saturable_inductor`): `Smooth L(i)` ($L_0, L_\infty, I_{\text{sat}}, n$),
    `Core B-H` (`M19 Silicon Steel`, `MnZn power ferrite`, or `Custom B-H` with air gap and `k_stack`), or
    monotone PCHIP `Flux table psi(i)`, plus `R(T)` copper loss and Steinmetz/eddy core loss.
  * *Solenoid Actuator* (`el_solenoid`): `Analytic reluctance` or `2D LUT` (`psi_lut` $\psi(i, x)$
    and optional `force_lut` $F(i, x)$), co-energy electromagnetic force, internal plunger
    mass-spring-damper-stop mechanics, or translational `shaft` coupling to Chrono.
* **Drives** (`machines.rs`, `control.rs`, after motulator): PMSM (dq flux states, saliency),
  induction machine (inverse-Γ), PM DC machine; they enter the circuit as a Norton equivalent per
  step (the linear state equations discretized with the same companion coefficients as the circuit,
  rotor speed held over the step). Carrier PWM with dead time, SPWM / SVPWM / DPWM, averaged or switching converters,
  FOC (speed PI, MTPA, current PI with decoupling, voltage limit, field weakening), open-loop V/Hz
  with ramp and boost, cascaded speed / current PI for a DC motor.
  * *Current loops* (FOC, DC drive): internal-model PI, k_p = α_c·L, k_i = k_p·(1 − e^(−T_s·R/L))/T_s (the PI zero
    cancels the sampled stator pole: first-order closed loop), voltage limited to k_u·V_dc/√3 (SVPWM; V_dc/2 SPWM;
    ±V_dc for the DC drive) with anti-windup to the realizable reference (the integrator stays R·i, so a limited
    step settles without an L/R tail). The speed integrators stop while the torque (current) the limited current and
    voltage realize falls short of the demand in the direction of the error: no wind-up, no latch, zero steady-state
    error wherever the reference can be reached. The FOC torque reference is limited to the torque of i_max on the MTPA curve.
  * *Field weakening* (`fw`): above base speed the d current is the largest one whose steady-state voltage
    |(R·i_d − ω_e·L_q·i_q, R·i_q + ω_e·(L_d·i_d + ψ_f))| stays at 95 % of the voltage limit (bisection on the
    machine's voltage equation each sample, i_q recomputed for the requested torque, current limit with d priority),
    bounded by −i_max and the MTPV point; beyond MTPV the q current is reduced. A slow integral trim (0.1·α_c) on the
    commanded voltage covers the dynamics and resistance drift. The drive follows the voltage / current-limit
    envelope at 0.95·v_max (about 7 % less torque than the full-voltage envelope at 3000 rpm for the 2.2 kW preset).
  * *Limits made visible*: drive controllers append the channels *modulation index* (|v|/(V_dc/√3), DC drive
    |u|/V_dc), *voltage demand / limit* (largest |v_unlimited|/v_max over each output interval, ≥ 1 means limited),
    *current limited* (1 if the current limit acted), for the FOC *realizable torque* and *id field weakening*, and
    last the 0/1 flag *voltage limited*; the AFE has the same limit channels, the DAB *phase shift demand / limit*,
    *current limited* and *phase shift limited*. The metrics give the share of
    the run at each limit and the run log notes every controller limited for more than 1 % of the run.
  * *Inverter voltage steps*: a new controller output of an averaged leg is a jump of the leg voltage; the circuit
    step restarts there (consistent derivatives), so the machines see an exact zero-order hold of the inverter
    voltage (formerly the trapezoidal stage integrated the change as a ramp: a volt-second error of ½·γ·h·Δv per
    sample, which left a 0.2 % current shortfall decaying with L/R).
  * *Rotor inertia*: with the shaft interface wired the machine turns with the Shaft line; its own mechanics attributes
    (inertia, friction, load, initial speed) are not used (model check warning when changed), and a speed
    controller's `j_est` must be the shaft-line inertia (warning when it is 0).
* **Grid converters and DC-DC** (`control.rs`): the *Active Front-End Controller* (voltage-oriented
  control of a three-phase PWM rectifier: synchronous-frame PLL on the sensed grid voltages, DC link
  voltage PI giving the d-axis current reference through the power balance, dq current PI loops with
  feed-forward and decoupling, SVPWM; converter currents are taken from the leg devices) and the
  *Dual Active Bridge Controller* (output voltage PI → output current command → phase shift D of the
  secondary bridge from I = n·V₁·D(1 − D)/(2·f·L)). The H-bridge has an open-loop *Square wave
  (phase shift)* mode (±V_dc at 50 % duty, adjustable delay against a common switching clock); a
  carrier phase change is taken over mid-way between two edges so that no glitch pulse appears.
* **Studies**: *Transient* — the circuit advances in sub-steps inside every Chrono step (down to
  `1e-15 s`); *Static* — DC operating point; *DC sweep* (`StudyKind::DcSweep`, `DcSweepSettings`) —
  1D linear or logarithmic sweeps and nested 2D parametric families across sources or component
  attributes (`Curves` tab); *Steady State* — AC sweep (amplitude, phase and dB spectra of voltages
  and currents, impedance probes) of the sources' AC magnitude / phase. A model without Chrono parts
  is a pure circuit simulation.
* **Coupling**: a motor's shaft interface wired to a Chrono shaft creates an externally driven
  `ChShaftsAppliedTorque` (bridge function `omp_shaft_torque_set`); the mean motor torque of the
  circuit sub-steps is applied each step and the shaft speed (with its acceleration for
  prediction) is read back — one Chrono step of lag.
* **Thermostat, battery, thermoelectric module, voice coil** (`circuit/cells.rs`):
  * *Thermostat / Thermal Switch* (`el_thermostat`): a two-valued resistance (`r_on` / `r_off`) between
    `p` and `n`, switched by the temperature of the node on its `heat` interface (open interface: the ambient of
    the circuit setup) with a hysteresis band `T_lo` … `T_hi`; action *opens on rising temperature*
    (heating control, over-temperature cut-out; optional manual-reset `latch`) or *closes on rising
    temperature* (fan control). The node temperature is exchanged once per Run Setup step, so the
    band should exceed the temperature change of one step. Channels: contacts closed, switching
    operations, sensed temperature.
  * *Battery (Cell / Pack)* (`el_battery`): Thevenin model with OCV(SOC) table (default generic NMC),
    series resistance `r0`, up to two RC pairs, `ns` cells in series and `np` in parallel, Coulomb-
    counted state of charge (`soc0` in %); heat I²·R0 + RC dissipation − I·T·dU/dT on its `heat`
    interface (the self-heating attributes act as for other devices).
  * *Thermoelectric Module (Peltier)* (`el_peltier`): Seebeck voltage α·ΔT in series with R between
    `p` and `n`; Peltier, Joule and conduction heat Q_c / Q_h between the thermal nodes on `cold` and
    `hot` (Peltier cooler or generator); data as module parameters (α, R, K) or datasheet maxima
    (I_max, V_max, ΔT_max at a rated hot side temperature).
  * *Voice Coil / Moving-Coil Actuator* (`el_voice_coil`): Thiele–Small loudspeaker driver, shaker or
    linear actuator: R_e, L_e, force factor Bl (optionally Bl(x)), moving mass, R_ms, K_ms. Built-in
    mechanics, or the `shaft` interface on a Shaft used as a translational coordinate; the AC sweep gives
    the motional impedance curve.
  * *Photovoltaic Module* (`el_pv`): single-diode model fitted to the datasheet (`isc`, `voc`,
    `ns`, ideality `n_id`, `rs`, `rsh`, temperature coefficients `a_isc`, `b_voc`); the photocurrent follows the
    irradiance function `irr`; the cell temperature is `T_cell` or, with an absorbing `area` and the
    `heat` interface wired to a thermal node (heating by the irradiance, cooling by convection), that node's.
  * *Voice coil*: the diaphragm area `sd` gives the channel *volume velocity* S_d·u [m³/s], the source
    strength of an Acoustic Point Source (*Study output channel*), see the loudspeaker radiation example.
  * *FOC controller* and *DC drive controller*: the `enable` function of time (1 running, 0 torque off: zero
    current and speed loop reset), e.g. after a holding brake engaged. The *V/Hz controller* has the same input
    (0: zero voltage and frequency, the ramp restarts from zero; with no current loop a still turning machine is
    braked by its back-EMF through the zero-voltage inverter).
  * Other circuit changes: the *Resistor* has an NTC law with the thermistor constant `ntc_b`
    (R(T) = R_ref·exp(B·(1/T − 1/T_ref)), 0 keeps the linear α); machines (`el_pmsm`,
    `el_induction`, `el_dc_motor`) have the optional `housing` interface and `housing_axis`.
* **Calculators** (`calc.rs`): Ohm's law, dividers, series / parallel, RC / RL / RLC time constants,
  resonance and the analytic RLC step response, reactance / impedance, first-order and Butterworth
  filters, power factor correction, LED resistor, buck / boost sizing, dB.
* **Examples** (topics *Electrical circuits* / *Electrical drives*): RC step (analytic τ = RC),
  RLC step (ζ = 0.5, 16.3 % overshoot), RLC AC sweep with impedance probe, buck (24 → 12 V,
  100 kHz, MOSFET + Schottky losses), boost (12 → 24 V), three-phase inverter with R-L load,
  bridge rectifier, induction motor V/Hz start-up (1459 rpm), PMSM FOC driving a Chrono flywheel
  (1500 rpm), DC motor lifting a Chrono arm, plus these drive-control and circuit studies:
  * *PMSM speed control: load step and reversal*: FOC speed loop rejecting an 8 N·m active
    (hoist-like) load from a Chrono Torque Source, then reversing with regenerative braking.
  * *PMSM torque control accelerating a flywheel*: FOC torque mode, α = T/J (29 rad/s after 0.29 s).
  * *PMSM servo swinging a robot arm*: trapezoidal speed profile through a 10:1 Chrono gear
    against gravity; the q-axis current follows the arm angle.
  * *PMSM drive with a switching IGBT inverter*: 10 kHz SVPWM, 1 µs dead time, PWM current
    ripple, conduction / switching losses and junction temperatures per device.
  * *EV DC fast charger: active front end and dual active bridge* (case parameters [vset] /
    [vbat]: 400 / 800 / 1000 V and 150 V): 480 V / 60 Hz grid → 800 V DC link (10 kHz AFE, unity
    power factor) → isolated 20 kHz dual active bridge (0.8 turns ratio, 50 µH) → battery; and
    *… output voltage setpoint steps (150–1000 V)* with a constant-current load.
  * *DC drive reversing with regenerative braking*: ±3000 rpm, supply current and energy
    flowing back to the source while braking.
  * *DC generator braking a flywheel*: ω = ω₀·e^(−t/τ), τ = J·(R_a + R_L)/k², 80 % of the kinetic
    energy into the load resistor.
  * *Induction motor V/Hz with a Chrono brake load*: open-loop scalar control, 2.7 % slip at 10 N·m.
  * *Sallen–Key active low-pass: AC sweep* (op amp as a VCVS; f0 = 1073 Hz, Q = 0.74) and
    *Wheatstone bridge and diode: DC operating point* (Static study, Newton for the diode).
  * *Loudspeaker driver: impedance curve and Thiele–Small parameters*: 6.5-inch woofer on 2.83 V,
    AC sweep 10 Hz–5 kHz: |Z| = 55.4 Ω at f_s = 45.9 Hz, minimum 5.63 Ω at 371 Hz, Q_ms = 4.85,
    Q_es = 0.55, Q_ts = 0.49.
  * *Off-grid PV system: module, LFP battery and load over a day*: 60-cell module (I_sc = 9.5 A,
    V_oc = 38 V, single-diode model) wired directly to an 8s 50 A·h LFP battery and a household DC load
    under a clear-sky irradiance with module heating: the battery clamps the module at 25.7–28.8 V
    (below its 31 V MPP), 231 W maximum, 1.56 kWh harvested, cells 53 °C at noon, SOC 40 % → 15 % →
    100 % → 34 %.
  * *Loudspeaker in a baffle: amplifier to radiated sound* (topic *Acoustics (WBM)*): the woofer chain
    of the impedance example in a Transient study (1 W into R_e at 300 Hz) drives a cone body through a
    Shaft–Body Translation; the coil's *volume velocity* S_d·u is the source of a WBM monopole plus
    its baffle image: on-axis SPL at 1 m = 86.7 dB, equal to the baffled small piston and to the
    Thiele–Small sensitivity (86.6 dB), 6 mW radiated; one-way coupling (no radiation load on the cone).
  * Applications (topic *Applications*): *Wind turbine drivetrain with a grid-connected induction
    generator* (3.5 m rotor, 2.2 kW generator at +3.4 % slip feeding 2.11 kW, gust ringing the
    drivetrain at 38.4 Hz against 37.9 Hz from the two-inertia formula), *Elevator hoist: PMSM
    drive lifting a car one floor* (FOC trapezoidal profile through a 20:1 gear, 6.14 N·m at constant
    speed against 6.13 N·m static imbalance; at 5.4 s the holding brake engages and 0.2 s later the
    drive is disabled with the FOC `enable` input, so the brake carries 6.14 N·m and the car does not
    drift) and *Washing machine spin cycle: unbalanced drum on a suspended tub* (PMSM to 1200 rpm,
    tub moving in the drum plane without rocking: peak 18.3 mm through the 240 rpm resonance, a
    4.08 mm circle at full spin against 4.09 mm from the forced-response formula).
* Limitations: PWM edges are quantized to the circuit step (resolved with `Steps per switching
  period` in Run Setup); AC analysis does not include the three-phase machines; the DC
  operating point of switched converters uses the average gate drive and is meaningful for
  non-switching circuits only; machine / controller models are linear (no saturation).

## Magnetics (`mag_*`)

Components of kind `mag_*` (library folder *Magnetics (0D reluctance, 2D / 3D FEA)*, pure-Rust
numerical core in `omp/src/mag/`) model 0D reluctance networks and 2D planar, 2D axisymmetric, and
3D magnetic finite-element domains using `faer` 0.24 sparse direct solvers and `num-complex` phasors,
coupled implicitly or explicitly to electrical circuits (`el_*`), thermal networks (`th_*`), control
blocks (`ctl_pid`), and Project Chrono mechanics.

* **Materials & core losses** (`materials.rs`, `loss.rs`):
  * *Nonlinear $B(H)$ curves*: odd cubic regularization near $B = 0$ joined to Fritsch–Carlson $C^1$
    monotone piecewise cubic Hermite interpolation (PCHIP) with an asymptotic $\mu_0$ slope above
    $H_{\max}$, guaranteeing a strictly symmetric positive-definite differential reluctivity tensor
    $\nu\,\mathbf{I} + 2\nu'\,\mathbf{B}\mathbf{B}^T$. Built-in presets are generic class-level analytic Fröhlich–Kennelly-type fits (values from open sources, cited in the code): *Silicon steel
    M19* (non-oriented electrical steel, M19-class), *M270-35A* (0.35 mm class), *Ferrite N87* (MnZn power ferrite), *1018 Steel*, *Permendur 49* (Fe-49Co-2V), *Cast iron*, or a `Custom` $B(H)$
    table.
  * *Permanent magnets*: linear recoil model $\mathbf{B} = \mu_0 \mu_{\text{rec}}(\mathbf{H} +
    \mathbf{M}_{\text{eq}})$ with temperature-dependent remanence $B_r(T)$ and intrinsic coercivity
    $H_{cJ}(T)$, plus demagnetization margin tracking ($H_\parallel < -H_{cJ}(T)$). Built-in grades:
    *N42 NdFeB* (sintered NdFeB, N42 class), *SmCo*, *Ferrite Y30*, *Alnico 5*, or *Custom*.
  * *Core loss & hysteresis*: classic Steinmetz ($p = k_s f^\alpha B_{\text{pk}}^\beta$) and Improved
    Generalized Steinmetz Equation (iGSE) for arbitrary waveforms, Bertotti 3-term separation
    (hysteresis $k_h$, classical eddy $k_c$, excess $k_e$), and a scalar Jiles–Atherton hysteresis ODE
    with minor-loop $\delta_M$ protection.
* **Tier 0 — 0D Reluctance Networks (`reluctance.rs`)**:
  * Modified Magnetic Nodal Analysis (MMNA) over magnetic scalar potential nodes $\mathcal{U}$
    [A·turns] and winding branch equations, supporting Static DC equilibrium, AC small-signal phasor
    linearization, and implicit transient stepping (Backward Euler, Trapezoidal, BDF2, TR-BDF2). Every
    connected 0D island requires at least one *Magnetic Reference* (`mag_ground`, $\mathcal{U} = 0$);
    0D nodes and FE domain pins cannot be mixed on the same magnetic node.
  * *Components*: `mag_ground`, `mag_mmf` (*Winding / MMF Source*: coupled implicitly to `el_*` via
    Thevenin companion matrix $v = R(T)\,i + L_{\text{end}}\,di/dt + N\,d\Phi/dt$, or driven by
    `i_src(t)` / imposed MMF; `heat` exports $I^2 R$ and reads $R(T)$), `mag_reluctance` (*Air Gap /
    Reluctance*: geometry $g_0, A$ or direct $\mathcal{R}$, *Square pole* / *McLyman* / *Carter*
    fringing, `mech` / `shaft` gap modulation $g(x) = g_0 + \text{stroke\_scale}\cdot x$ with
    virtual-work force/torque $F = -\frac{1}{2}\Phi^2\,d\mathcal{R}/dx$ applied to Chrono),
    `mag_core` (*Saturable Magnetic Core*: length, area, stacking factor $k_{\text{stack}}$, PCHIP
    $B(H)$, Steinmetz/iGSE/Bertotti/Jiles–Atherton, `heat` export), `mag_pm` (*Permanent Magnet (0D)*:
    Norton recoil branch with thermal demagnetization check), and `mag_flux_probe` (zero-MMF-drop
    $\Phi$, $B = \Phi/A$, $d\Phi/dt$, `sig` output).
* **Tier 1 — 2D Planar & Axisymmetric FEM (`fem2d.rs`, `axi.rs`, `sliding.rs`, `force.rs`)**:
  * `mag_domain_2d`: 2D planar vector potential $A_z$ on `Tri3` and `Tri6` multi-region meshes (from a
    bound `GeometryAsset` or inline `regions` JSON), supporting *Magnetostatic*, *Time-harmonic (MQS)*,
    and *Transient (MQS)* formulations with exact consistent Newton–Raphson + Armijo backtracking line
    search, Dirichlet $A = 0$ or Kelvin far-field Robin outer boundaries.
  * `mag_domain_axi`: 2D axisymmetric singularity-free modified flux $u = r\,A_\phi$ in meridional
    $(r \ge 0, z)$ coordinates on `Tri3` / `Tri6` (L'Hôpital axis $B_z$ recovery on `Tri6`).
  * *Sliding-band mortar coupling* (`sliding.rs`): fixed-topology 1D circular and linear air-gap mortar
    Lagrange-multiplier projection (`sliding_band` on `mag_motion_link`) across stationary stator and
    moving rotor sub-meshes, eliminating remeshing sawtooth noise in torque/force waveforms.
  * *Force & torque*: Arkkio air-gap torque, Maxwell Stress Tensor (MST), Coulomb–Eggs virtual work,
    and distributed nodal Maxwell/Lorentz forces mapped onto Chrono structural FE parts (`map_fe_loads`).
* **Tier 2 — 3D FEM & Biot–Savart (`biotsavart.rs`, `fem3d_scalar.rs`, `gauge.rs`, `fem3d_edge.rs`)**:
  * `mag_domain_3d` on `Tet4` / `Tet10` meshes dispatches between:
    * *Scalar potential ($\phi_m / \phi_r$)*: total $\phi_m$, reduced $\phi_r$ ($\mathbf{H} =
      \mathbf{H}_s - \nabla\phi_r$), and coupled two-potential $\phi_m$–$\phi_r$ with analytic /
      semi-analytic Biot–Savart coil source fields (Hanson–Hirshman straight segments, elliptic-integral
      circular loops, coaxial solenoids, rectangular coil blocks).
    * *Edge elements ($H(\mathrm{curl})$ $\mathbf{A}$–$V$)*: first-order Nédélec Whitney 1-forms on
      `Tet4` with tree-cotree gauge (`Tree-cotree`, `Regularized`, `Tree-cotree + reg`), discretely
      solenoidal coil currents $\mathbf{J}_s = -\sigma_c \nabla\phi_c$, and *Magnetostatic*,
      *Time-harmonic (MQS)*, and *Transient (MQS)* solves.
* **Shared FE components & cross-domain couplings (`link.rs`, `viz.rs`)**:
  * `mag_winding` (*FE Winding / Coil*): stranded or solid massive conductor bound to named mesh
    regions (with optional `return_region`) or 3D Biot–Savart coil primitives (`Circular loop`,
    `Coaxial solenoid`, `Rect loop`), wired to `el_*` pins or prescribed `i_src(t)`, and exporting
    copper + eddy losses to `heat`.
  * `mag_magnet` (*FE Permanent Magnet Region*): `Uniform`, `Radial`, or `Halbach` magnetization
    patterns with `B_r(T)`, `H_cJ(T)`, and `demag margin` tracking.
  * `mag_motion_link` (*Magnetic–Mechanical Motion Link*): couples moving regions to Chrono 3D rigid
    bodies, 1D shafts, or structural FE parts.
  * `mag_field_probe` (*Spatial Field Probe*): samples `|B|`, `Bx`, `By`, `Bz`, `|H|`, `Jz` and `Az` at a
    point, feeding `ctl_pid` through its `out` signal interface. `Az` is the out-of-plane vector potential
    [Wb/m] in 2D planar domains and the flux function r·A_φ [Wb] in axisymmetric domains; it is not defined
    in 3D domains (model-check error).
  * *Visualization & results*: exports `MagViz` / `Mag3dViz` field overlays, scalar metrics (`peak |B|`,
    `stored energy`, `eddy loss`, `core loss`, `copper loss`, `electromagnetic force |F|`,
    `electromagnetic torque |T|`), and harmonic `FieldResult` outputs in *Steady State* studies.
  * *Assumptions*: MQS formulations neglect displacement current $\partial\mathbf{D}/\partial t$
    (quasi-static regime, geometry small compared to wavelength); 2D planar models neglect end-winding
    fields unless `r_end` / `l_end` are supplied on `mag_winding`.

## Heat transfer (lumped thermal network)

Components of kind `th_*` (library folder *Heat transfer*, `omp/src/thermal_net.rs`) model heat
dissipation without finite elements, and couple circuits to thermal FE parts.

* **Components**: Thermal Mass (C, or m·c_p), Fixed Temperature T(t), Heat Flow Source P(t),
  Conduction (R, G or k·A/L between interfaces a and b), Convection (h·A to the node on *fluid*, or to
  T_f(t) when that interface is open), Radiation (ε·F·σ·A·(T⁴ − T_env⁴) to the node on *env*, or to
  T_env(t)). Heat interfaces (orange) wired together form a node; temperatures are in kelvin.
  Coolant Flow (a directed stream *in* → *out* that carries ṁ·c_p·T of the upstream node into the
  downstream node, upwind; flow rate in L/min times a pump-speed function, fluid ρ and c_p, optional
  pump losses added to the fluid; sections of a series loop name the pump in *Same flow as* and
  follow its flow). Wire Thermal Masses (well-mixed coolant volumes) and Coolant Flows into a ring
  to model a liquid cooling loop. Exothermic Reaction (`th_reaction`): heat released by a chemical
  reaction at the temperature of its node, conversion X with dX/dt = A·exp(−E_a/(R·T))·(1 − X)ⁿ and
  heat flow Q_total·dX/dt (channels: conversion, reaction rate, heat released); on a cooled Thermal
  Mass it shows Semenov ignition / extinction and thermal runaway (catalyst pellets, reactive
  particles, decomposition reactions of battery cells). Several reactions may share a node.
* **Heat pipe and shaft-driven pump**: *Heat Pipe / Vapor Chamber* (`th_heat_pipe`, interfaces `evap`,
  `cond`): Q = G·ΔT with a high conductance G inside its operating range (`T_min` … `T_max`), limited to the capillary
  limit `q_max` (the evaporator end then heats up), and only the wall conductance `g_off` when frozen or dried out.
  *Coolant Pump / Fan (shaft)* (`th_pump`, interfaces `in`, `out`, `shaft`): affinity laws, flow ∝ speed
  (`q` at `n_rated`), shaft power ∝ speed³ (`p_rated`), loading its Chrono shaft with P/ω and heating the fluid with
  the fraction `heat_frac`; Coolant Flows can follow it (*Same flow as*).
* **Electrical loads**: resistors, inductors, diodes, MOSFETs, IGBTs, motors, batteries, PV modules, thermoelectric modules and voice coils have a heat interface (a *Thermostat* senses the node on its heat interface; a *Peltier module* has a `cold` and a `hot` interface).
  Wired, their losses flow into the node and their temperature (for power devices the case
  temperature, the junction adds the junction → case Foster stages) comes back from it.
* **FE coupling**: a heat interface wired to a painted surface (connection area) of a multiphysics
  thermal / thermo-elastic FE Solid Part turns that surface into a node (area-weighted mean
  temperature). Conduction and convection to it become `ChLoaderHeatConvection` face loads
  (h = G/A, fluid temperature = the other end), radiation `ChLoaderHeatRadiation`, sources and
  circuit losses a `ChLoaderHeatFlux` of P/A, a Fixed Temperature fixes the surface nodes. Two
  FE parts couple through a Conduction between their painted surfaces.
* **Time stepping**: staggered, one exchange per Run Setup step (FE loads use the network
  temperatures at the start of the step; the network then takes a backward-Euler step with the
  new FE surface temperatures and the circuit losses; radiation by Newton iterations). The Static
  study gives the steady state of a network without FE coupling.
* **Examples** (topic *Heat transfer*): power resistor on a lumped heat sink (≈ 49 °C sink,
  86 W convection + 19 W radiation), and a resistor heating an FE aluminium plate through a
  thermal pad, cooled by convection and radiation from its painted top face.
  The *liquid-cooled EV charging cable* example closes an electro-thermal loop: a 500 A charging
  session heats two copper conductors and the two connector pins (contact resistance, α = +0.0039
  /K), a mineral-oil ring (tank → pump → radiator → supply hose → connector → return hose) carries
  the heat to a fan-cooled radiator; three cases compare healthy contacts, worn contacts (pins
  ≈ 94 °C) and a degraded pump (oil ≈ 86 °C).
  *Battery thermal runaway: internal short and cell-to-cell propagation* (topic *Reactive heat transfer*):
  four 18650 cells on a cold plate, each with its decomposition chemistry (20 kJ, E_a = 150 kJ/mol) as an
  Exothermic Reaction; a shorted cell (latching Thermostat at 300 °C) runs away at ≈ 710–740 °C: touching cells
  (R_cc = 1 K/W) pass it on to all four, a spacer (R_cc = 40 K/W) keeps the others at 25–49 °C (Semenov criterion).
  Further examples: *Room heating with a thermostat over a winter day* (2 kW heater behind a bimetal
  thermostat 20–21 °C, UA = 80 W/K, 89 switching operations, mean heater power 1.64 kW);
  *EV battery module: drive-cycle heating and PID-controlled liquid cooling* (12s4p NMC pack,
  30 min drive cycle, PID pump speed holds 35 °C, SOC 90 % → 27 %); *Thermoelectric fridge with PID
  control, and an exhaust heat generator* (TEC1-12706-class module holds the cabinet at 5 °C with
  7.6 V and COP 0.67; a second module as generator delivers 3.1 W at 3.9 %).
  *Liquid-cooled power electronics: PID pump speed with a load step* (`ctl_pump_flow_cooling`: 2 kW cold plate
  on a water-glycol ring with a shaft-driven pump, a Speed Motor commanded by a PID Controller and a radiator,
  UA = 250 W/K to 35 °C air; the 65 °C set-point needs ṁ·c_p = 200 W/K, 3.40 L/min, 205 rad/s at 2 kW from the
  energy balance T_plate = T_amb + Q/UA + Q/(ṁ·c_p) + Q/G; at 0.6 kW the pump idles at its 60 rad/s minimum
  and the plate sits at 51.2 °C with the integrator held at zero; at the load step the plate peaks at 67.7 °C,
  against 89 °C without anti-windup).

## Control blocks (`ctl_*`)

`ctl_pid`, the **PID Controller** (`omp/src/control.rs`; library folder *Electrical*, also listed
under 3D), is a sampled-data controller that crosses physics domains and has **no interfaces**: it names a
*measured channel* (`meas`, `'Component | channel'` exactly as listed in the Plots tab, e.g.
`'Cabin | temperature'`; the channel name may be shortened while unique), a setpoint function of time
(`sp`, in the unit of the channel) and a *driven input* (`target`, `'Component | attribute'`). Each
Run Setup step (or each `ts`) it samples the channel at the end of the previous step, computes
u = bias + K_p·e + K_i·∫e·dt − K_d·dy/dt with output limits `u_min` / `u_max`, anti-windup
and *direct* (e = setpoint − measurement) or *reverse* action, and holds u over the step (zero-order
hold). Discretisation: the integral adds K_i·e·h over the interval of the actual length h between two
samples with the error held from the last sample, the derivative acts on the measurement (no kick at
set-point steps) as the backward difference over h, optionally low-pass filtered (`kd_tau`), so K_i and
K_d keep their meaning for any step; the set-point is evaluated at the sampling instant. The first
sample has no integral and no derivative (u = bias + K_p·e), the integral starts at 0. A measured value
or set-point that is not finite holds the output and the state and writes one line to the run log.
Whitelisted driven inputs:

| Target component | Attribute | Output means |
|---|---|---|
| Heat Flow Source (`th_heat_source`) | `P` | heat flow [W] |
| Coolant Flow (`th_flow`) | `speed` | pump speed fraction [-] |
| Fixed Temperature (`th_temperature`) | `T` | temperature [K] |
| Convection (heat network, `th_convection`) | `h` | heat transfer coefficient h [W/(m²·K)], e.g. fan speed (between lumped nodes; not on a painted FE surface, whose face load is fixed) |
| Voltage Source (`el_vsource`) | `dc` | DC voltage [V] |
| Current Source (`el_isource`) | `dc` | DC current [A] |
| FOC Controller (`el_foc`) | `ref` | speed [rpm] or torque [N·m] reference, by its control mode |
| DC Drive Controller (`el_dc_ctrl`) | `ref` | speed reference [rpm] |
| V/Hz Controller (`el_vhz`) | `f_ref` | stator frequency reference [Hz] |
| Refrigerant Compressor (`ref_compressor`) | `rpm` | compressor speed [rpm] (drive *Speed over time*) |
| Expansion Valve (`ref_valve`) | `opening` | opening as a fraction of the design flow area (0–5, 1 = design), e.g. superheat control. Dynamic loop, thermostatic or high-pressure valve: the valve follows the command through its actuator lag instead of its own controller; refused (run error) for a fixed orifice or the quasi-steady model |
| Gas Orifice / Throttle (`gas_orifice`) | `open` | opening fraction [-] (0–1) |
| Gas Valve (`gas_valve`) | `f` | opening fraction [-] (0–1; *Opening from* = Time function) |
| Throttle Body (`gas_throttle`) | `pos` | throttle position [%] (*Position from* = Position over time) |
| Rotary Motor (`motor_rot`) | `fn` | set-point of *Speed* control [rad/s] or *Torque* control [N·m], positive about the motor axis |
| Linear Actuator (`motor_lin`) | `fn` | set-point of *Speed* control [m/s] or *Force* control [N], positive along the actuator axis |
| Speed Motor (`motor_speed`) | `speed` | relative speed output − stator [rad/s] |
| Torque Source (`torque_source`), Applied Torque (`applied_torque`) | `torque` | torque on the output shaft [N·m] |

The Chrono set-points are Chrono functions: the controller drives them through a constant function that it
updates once per Run Setup step (the output is held over the step). Angle / Position control of a motor cannot be
driven (its set-point is a trajectory), nor can the `th_pump` speed (it is the speed of its shaft: drive that with
a Speed Motor or a drive controller instead). Output limits (`u_min`, `u_max`) clamp the output of every target and
the integral stops while the output sits at a limit and the error pushes it further out (anti-windup). Any other
target, and a second controller on an input already driven, is a model error; the first lists the valid targets.

*Switch off below the minimum* (`below_min` = *Switch off*, default *Hold minimum*, which keeps the output at `u_min`): a
variable-speed machine (inverter compressor with 20–30 % minimum speed, pump or fan drive) cannot run slower than its
minimum; when the demand falls below what the minimum delivers it stops and restarts when the demand has recovered.
With the unclamped demand v = bias + K_p·e + I − K_d·dy/dt the controller is a two-state machine:
ON → OFF when v < `u_min` − `off_margin` (and the run has lasted `min_on`), OFF → ON when v ≥ `u_min` + `on_margin`
(and the stop has lasted `min_off`). While OFF the output is exactly `off_value` (0; it must be below `u_min`) and the
*enabled* channel is 0 (1 otherwise, always 1 with *Hold minimum*; it is the last channel of the block). The band
(`off_margin` + `on_margin`) / K_p is the hysteresis in units of the error; `on_margin` = 0 restarts exactly when the
loop demands the minimum, so the output starts at `u_min`. The defaults of the margins and times are 0 (generic use:
heater, pump, valve; the model check warns when all are 0, since the output may then switch at every sample); a
compressor typically uses `min_off` = 180 s, `min_on` = 60 s and a margin of a few percent of the speed range. The
integral is not reset at a restart (v is continuous). The anti-windup clamp is applied against the switch-off level
`u_min` − `off_margin` (also with *Anti-windup* off): below it the integral cannot wind down, but it keeps integrating while
the error calls for more output, so the demand climbs back through the restart level; inside the band it integrates in both
directions, so over a cycle the error integrates to zero and the controlled quantity oscillates around the set-point
(a clamp at `u_min` itself would freeze the integral at its highest value and leave the room below the set-point). It works with every
target and with both actions. Example: *Room air conditioner* (`ref_heat_pump_pid`); tests `control_pid_cutoff_*`.

Channels of the block: setpoint, measurement, error, output, integral and enabled (examples: the battery cooling,
thermoelectric fridge and room examples above, the *room air conditioner* of the Refrigeration section, the
*liquid-cooled power electronics* example (`ctl_pump_flow_cooling`: PID → Speed Motor → coolant pump shaft, minimum
speed and anti-windup) and *cruise control* (`ctl_cruise_control`, topic *Mechanisms*: PID → Linear Actuator in
Force control on a 3° slope; PI against P only, 3 kN force limit; cases `[ki]`).

## Gas dynamics, combustion and engines (Cantera)

Components of kind `gas_*` (library folder *Gas dynamics, combustion & engines*, physics filter
*Fluids & combustion*, `omp/src/gas/`) form a network of gas volumes, pipes and flow elements that
runs inside the Transient study, co-simulated with Chrono, and is analysed as a plane-wave
acoustic network in the Steady State study. Gas interfaces (cyan) carry pressure, temperature,
velocity and the full species composition of the mechanism.

* **Thermodynamics, chemistry**: the *Gas Setup* selects a Cantera YAML mechanism (`gri30.yaml`
  natural gas / propane / hydrogen, `h2o2.yaml`, `nDodecane_Reitz.yaml`, `air.yaml` or any file).
  Species data (NASA-7 / NASA-9 polynomials) are read from the file, so the ideal-gas mixture
  properties are Cantera's; mixture polynomials on the union of the temperature break points make
  a mixture evaluation as cheap as one species. Chemistry per component: frozen, **equilibrium**
  (Cantera `equilibrate("UV")`: fast chemistry, instant burning), **detailed kinetics** (an
  adiabatic constant-volume Cantera reactor per study step, operator-split from the flow), or a
  **global one-step** Westbrook–Dryer rate, which can be **calibrated to Cantera ignition delays**
  (activation energy and rate multiplier from two constant-volume ignition delays). The
  Chapman–Jouguet speed of reactive ducts is logged.
* **Volumes**: *Volume / Plenum* (manifolds, air boxes, receivers, stirred reactors, wall heat
  transfer), *Combustor* (volume + fuel injector + chemistry: gas turbine and burner
  combustors as perfectly stirred reactors), *Ambient / Open End* (reservoir of p(t), T(t),
  composition; the radiation impedance of the open end in the frequency domain).
* **Pipes**: *Pipe / Duct* — quasi-1D finite volumes for the compressible Euler equations with
  species transport (HLLC fluxes, MUSCL / minmod reconstruction, second-order SSP Runge–Kutta),
  straight, tapered, conical, exponential-horn or tabulated area A(x), Blasius / Darcy friction,
  bend losses, Dittus–Boelter wall heat transfer, pressure probes. Pipe ends are closed when
  unconnected, open into volumes (Riemann problem against the gas at rest), joined to other pipe
  ends (area jumps; three or more ends form a junction volume) or fed by flow elements.
  *Expansion Chamber Muffler*, *Helmholtz Resonator* (neck + cavity) and *Quarter-Wave
  Resonator* are built from pipes and volumes. *Reactive Duct / Annulus* adds chemistry,
  distributed injection from a feed node, distributed axial exhaust, periodic ends (an annulus)
  and an ignition / inert region: rotating detonation engines, pulse detonation tubes, pulsejets,
  supersonic-combustion duct experiments. With a feed, the injected reactants are treated as a stratified
  fresh layer: they react only once a shock compresses a cell above 2.5× its refill pressure, not
  by mixing with the products left in the cell (a 1D annulus would otherwise relight instantly).
* **Flow elements**: *Orifice / Throttle* (isentropic compressible orifice flow, choked, opening
  f(t)), *Valve* (time function or cam profile over the crank angle of a shaft, check valve),
  *Nozzle* (converging / con-di, exit Mach from the area ratio, thrust ṁ·u_e + (p_e − p_b)·A_e on a
  Chrono body; the *Rocket Nozzle (contour)* also has 2D axisymmetric and 3D finite-volume models, see
  below), *Turbo Compressor* (Moore–Greitzer characteristic scaled with the tip speed, duct
  inertia: surge; efficiency island; absorbs shaft power), *Turbine* (equivalent-nozzle swallowing
  capacity, efficiency over the blade-speed ratio; drives the shaft), *Injector / Mass Source*,
  *Acoustic Source* (volume velocity), *Microphone* (monopole far field of the volume velocity
  leaving the open ends of its node, retarded time; overall SPL).
* **Engine Cylinder**: slider-crank volume (bore, stroke, rod, compression ratio, four- or
  two-stroke, crank-angle offset for the firing order), intake and exhaust valves (open / close
  cycle angles, lift, diameter, count, C_d), combustion by a **Wiebe** burn rate (spark ignition),
  **Cantera detailed kinetics** (HCCI, knock, compression ignition with direct injection) or a
  global one-step rate, premixed charge or direct injection, Woschni / Hohenberg wall heat
  transfer. Cycle angle 0 = firing TDC, −360 … 360 for four-strokes (intake opens near 350,
  closes near −140). Coupling: the *crank* interface on a Chrono shaft (the indicated torque
  (p − p_crankcase)·A·dx/dθ drives it, its angle times the cycle), or the *piston* interface on a
  Chrono body moving in the bore (the gas force pushes it, *housing* takes the reaction: engine
  mounts, 3D slider-cranks); unconnected, the crank turns at a given speed. Metrics of the last
  complete cycle: net IMEP, indicated work / power, **indicated efficiency** (per fuel energy
  supplied, with *fuel energy supplied per cycle*) and **indicated efficiency (per energy released)**,
  peak pressure and its angle, CA50; the channel *wall heat loss (step mean)* gives the heat to the
  walls.
* **Heat interfaces and reaction on the housing**: *Volume / Plenum*, *Combustor*, *Pipe / Duct* and *Engine Cylinder*
  have a `heat` interface: wired to a thermal network node (liner, head, coolant jacket, a Thermal Mass),
  the wall temperature is the node's and the wall heat flows into it (the Dittus–Boelter, Woschni /
  Hohenberg and h·A models then use that temperature; without the interface the *Wall temperature (heat
  interface open)* attribute applies). *Turbo Compressor*, *Turbine* and *Engine Cylinder* have the optional `housing`
  interface (attribute `housing_axis`, the shaft axis in the frame of
  the wired body): the reaction of the shaft torque acts on that body (engine roll torque on its
  mounts, compressor reaction on its casing); unwired, it goes to ground. *Helmholtz Resonator* has
  `end_corr` (neck end corrections L_eff = L + 0.85·r + 0.61·r).
* **Co-simulation**: every Run Setup step, shaft angles / speeds / accelerations and piston
  positions are read from Chrono; the network sub-steps over the step (acoustic CFL, volume
  throughput and orifice stiffness limits) with the kinematics extrapolated inside the step; the
  mean torques, piston forces and thrusts of the step act on Chrono during its step. Compressor
  and turbine shaft interfaces on one Chrono shaft form a spool (turbochargers, gas generators).
* **Frequency domain** (Steady State study): the network is linearized about its initial state
  into a plane-wave transfer-matrix / nodal-admittance network (`gas/acoustic.rs`): pipes as
  chains of uniform segments with Kirchhoff viscothermal losses, volumes as compliances, flow
  elements as inertances, open ends with unflanged / flanged radiation impedance, pressure
  release or anechoic terminations. Outputs: pressures and SPL along the system, transmission loss
  of an anechoic source → anechoic termination rig, input impedance, radiated power and the far-field
  SPL at the microphones.
* **Examples** (topics *Gas dynamics*, *Combustion*, *Exhaust acoustics*, *Engines*,
  *Propulsion*): Sod shock tube, organ pipe resonance, Helmholtz resonator, tank blowdown,
  constant-volume ignition (Cantera), expansion-chamber transmission loss, exhaust system
  noise, single-cylinder and inline-four SI engines with exhaust noise, a 3D slider-crank engine,
  HCCI with Cantera kinetics, a turbojet on a thrust stand, a rotating detonation engine and a
  pulse detonation tube, and two coupled industry examples: *Engine cooling system* (fired
  single-cylinder SI engine at 3000 rpm, cylinder wall heat through the `heat` interface into liner / head,
  coolant jacket, pump and radiator: IMEP 11.0 bar, indicated efficiency 0.39, coolant ≈ 91 °C,
  radiator ≈ 7.3 kW ≈ 21 % of the fuel energy) and *Micro gas-turbine genset* (≈ 35 kW class:
  compressor, combustor, radial turbine and a DC generator on one shaft, 128 000 rpm, pressure ratio
  3.56, turbine ≈ 124 kW = compressor ≈ 89 kW + generator ≈ 36 kW, 12 % electrical efficiency).

### Rocket nozzle: 2D axisymmetric and 3D finite-volume models

The *Rocket Nozzle (contour)* component (`gas_rocket_nozzle`) has a **Flow model** choice. *Quasi-1D*
(the default) is the pipe of the gas network along the wall contour described above. *2D axisymmetric*
and *3D* solve the compressible, multi-species, reacting **Euler equations** (no viscosity, no
turbulence) by finite volumes on a body-fitted grid generated from the same wall contour (the built-in
Rao bell or cone, or the 2D geometry profile `wall`). They show what the area-averaged model cannot:
the flow turning at the throat, the divergence loss of a bell, oblique shocks, the shape of an internal
shock, and in 3D a side force and moment. They need a Transient study.

* **Numerics**: HLLC fluxes, switched to HLLE next to strong pressure jumps (no carbuncle at
  grid-aligned shocks; Toro 2009, Einfeldt 1988, Quirk 1994); second-order least-squares
  reconstruction with the Venkatakrishnan limiter; explicit SSP-RK2 at the Courant limit
  (`cfl`, default 0.45), sub-stepping inside every study step. Slip walls. One face-based code serves
  both models: the 2D model is the 3D code on a thin wedge (so the axisymmetric source term is exact),
  and the 3D grid has one polygonal core cell on the axis and rings whose cell count doubles outwards
  up to `n_theta`, so no sliver cell at the axis limits the time step. Cells with a non-physical state
  fall back to first order, and floor / cap events are counted in the run log.
* **Chemistry** (`chem`): *frozen* (the chamber composition is carried through), *shifting
  equilibrium* (every cell at chemical equilibrium: a table of the equilibrium composition over
  temperature and the partial density of the reactive part, built once per run for the chamber's
  element composition with an element-potential solver on the mechanism's NASA polynomials, applied
  after every flow step; Gordon & McBride 1994, NASA RP-1311) or *finite-rate* (native kinetics of the
  Cantera mechanism: elementary, three-body and Lindemann / Troe falloff reactions, an L-stable
  Rosenbrock integrator per cell, operator-split every `n_chem` flow steps; checked against a Cantera
  constant-volume reactor at the first hot step, and reported in the log). Cells whose reactive part
  has a different element composition than the chamber's (the mixing layer between an initial fill
  or ambient air and the products) stay frozen in the equilibrium model; finite-rate kinetics apply
  to every cell above 600 K, so H2 in the plume burns with entrained air.
* **Grid** (`n_ax`, `n_rad`, `n_theta`): axial cells are clustered towards the throat. Start with 120
  × 30 cells for 2D (up to 200 × 50 for grid studies) and 80 × 12 × 24 or coarser for 3D;
  `n_theta` is a multiple of 4. The step is set by the smallest cell (the throat: r_t / `n_rad`).
* **Coupling**: the volume wired to `in` (Combustor or Volume) is the stagnation state of the inflow
  (inlet: static pressure from the interior, T on the isentrope from the chamber state; the chamber
  gas at rest when the nozzle pressure reaches it). The mass flow it draws leaves that volume at its
  enthalpy during the study step, and the exit flow enters the node at `out` (Ambient or Volume) with
  its mean total enthalpy and composition, so a chamber pressurizes and empties through the nozzle in
  a network. The interface `mount` wires a Chrono body: the force and the moment of the flow on the
  engine (wall pressure plus the head-end force of the chamber, with the ambient pressure on the rest
  of the outer surface) act on it as six load functions **in the body frame**, so they follow a
  gimballed body. `dir` is the thrust direction (the nozzle axis points the other way), `pos` the
  throat center in the body frame (the point the moment is taken about: a gimbal joint at the throat
  sees only the side moment) and, in 3D, `side` the reference transverse direction from which the
  azimuth and the side-force components are measured. The flow is computed in the nozzle frame; the
  inertial terms of the rotation of a gimbal (a few rad/s) are neglected against the pressure gradients.
* **Initial flow** (`init`): *At rest* fills the nozzle with the initial state (a start-up from rest,
  the starting shock runs through the bell; fill it with a gas close to the products if you can,
  see the limitations); *Steady quasi-1D flow* maps the frozen quasi-1D solution of the chamber's
  initial state onto the grid, for a chamber that starts at its operating state and a short run to
  steady operation.
* **Back pressure and the external region** (`domain`): *Exit plane at the back pressure* ends the
  grid at the exit, as the quasi-1D model: if the back pressure is below the normal-shock pressure of
  the mean exit state the nozzle is started and the shocks of an over-expanded plume are assumed
  outside; above it the exit flow is subsonic at the back pressure, with backflow from the ambient at
  rest, which pushes or keeps a shock in the nozzle. In 3D `pb_asym` δ varies the back pressure
  around the circumference as p_b (1 + δ cos φ) (a model of an asymmetric ambient or diffuser). With
  *External region* the grid continues downstream of the exit into a cylinder of ambient gas of
  `ext_len` exit radii (default 10) and radius `ext_rad` exit radii (default 3), with `ext_nx` axial and
  `ext_nr` radial cells (40 and 12). The nozzle rings carry on at the exit radius, the annulus
  around the exit is the engine base (slip wall), and the outer cylinder and downstream end are a far
  field against the ambient state of the node at `out`, moving with `v_amb` (flight speed along the
  axis, cross flow; in 2D only the axial component). Plume (lip shocks, Mach disk, mixing layer),
  over-expansion and a shock that enters the nozzle now follow from the flow without the exit-plane
  shock test, and the base pressure acts on the engine. Keep the far field a few exit radii away
  (it reflects somewhat) and wider than an under-expanded plume. The external region adds about
  50–70 % more cells.
* **Side load in an inviscid model**: a viscous nozzle separates from the wall in an asymmetric way,
  which causes most real side loads; this model has no separation. A side force appears only where
  the flow inside the nozzle is subsonic and can be asymmetric: behind an internal shock (over-expanded
  start-up, high back pressure), in backflow, or at shut-down. The asymmetry comes from `pb_asym` (exit
  plane mode) or from a cross flow `v_amb` (external region). A fully started nozzle with a supersonic
  exit stays symmetric inside and produces no side force, whatever the cross flow does to the plume.
* **Contacts between gases** (`contact`): *Conservative* (default) conserves mass, momentum, species
  and energy exactly, but at a sharp contact between different gases (cold initial fill or ambient air
  against hot products: γ 1.4 against 1.2, a temperature ratio near 10) pressure and velocity
  oscillate (Karni 1994, Abgrall 1996). In the start-up from a cold fill that shows as floored
  near-vacuum cells, and in the mixing layer of an external region as counted floor events and
  first-order retries; mass is still conserved to round-off. *Double flux* (Abgrall & Karni 2001,
  Ma, Lv & Ihme 2017) evaluates the energy flux of the cells within two cells of a composition jump
  with a frozen equation of state, which keeps pressure and velocity uniform across the contact (in a
  prototype H2O at 1000 K against N2 at 300 K: error 1e-2 → 1e-6) and removes the floor events. The
  price: the energy of the numerically mixed gas is not conserved (1.25 % of the sensible inflow energy in
  a 2 ms start-up from rest at 1.2 kPa, reported as the metric *double-flux energy re-synchronization*),
  and the run is about 2.4 times slower (69 s against 29 s on 120 × 30 cells, idle machine). The thrust and Isp
  of that start-up agree within 0.01 %. Use it for short runs with a sharp contact and
  a result that depends on the pressure there; it is not needed for a nozzle that starts
  at its steady flow, and a single-gas flow is computed identically in both settings. In a
  start-up from a cold fill that crosses the whole nozzle the accumulated energy error is large
  (it cooled the gas and kept the chamber from pressurizing in a first version), so keep the
  default there.
* **Results**: the channels of the quasi-1D model, plus *mass flow (inlet)*, *thrust (exit
  momentum)* (the exit-plane momentum thrust ṁ·u_e + (p_e − p_b)·A_e, equal to the hardware thrust
  at steady state), *mass in nozzle*, *side force* (magnitude), *side force (reference direction)* and
  *(normal direction)*, *side moment (throat)*, and *mount force x / y / z* and *mount moment x / y /
  z* (body frame). The mass balance of the domain, the energy re-synchronization of double flux and
  the counts of floor / cap events are metrics and log entries. The cell fields (pressure,
  temperature, density, velocity components in the nozzle frame, frozen Mach number and the reported
  species) are stored with the result frames, every `field_every`-th one (default 1; raise it for long
  runs on large grids to keep the result small). The **Nozzle** result tab shows them in the
  meridional plane (the upper half at azimuth 0, the lower half at 180° in 3D, mirrored in 2D), with
  the wall contour, the throat, the engine base and the external region, a robust color range (0.5–99.5 %
  of the cell values; full min–max optional) and the values of every field under the pointer; the 3D
  Animation draws the nozzle as a surface of revolution colored by the wall pressure, at the pose of the
  body wired to `mount`, with the field plane inside, and the 3D model preview shows its wall (and the
  external region's outline) before a run.

**Verification** (H2 / O2 at O/F 6, 7 MPa chamber, the 80 % Rao bell of the *Rocket nozzle* example
with ε = 40, mechanism h2o2.yaml, against the steady quasi-1D analysis at the final chamber state):

| Check | Result |
|---|---|
| Thrust coefficient against quasi-1D, vacuum, frozen, 960 / 3600 / 10 000 cells | ratio 0.9871 / 0.9886 / 0.9882: the 1.1–1.3 % divergence loss of a bell (exit angle alone ½(1 + cos θ_e) = 0.9935; Rao bells 0.985–0.992, Sutton & Biblarz 2017) |
| At 1 atm, from rest | ratio 0.983 (the pressure term (p_e − p_b)·A_e is negative, so the divergence loss acts on the momentum term only) |
| 3D without asymmetry against 2D (80 × 12) | C_F within 0.02–0.03 %; side force 1e-11 N |
| Mass balance | 1e-15 … 1e-8 of the inflow (conservative scheme, round-off) |
| Hardware against exit-plane thrust, start-up from rest | within 0.3–0.4 % |
| c* against quasi-1D | 0.6 % above (the two-dimensional sonic line passes less mass, C_d ≈ 0.994) |
| Chemistry ordering (Isp, vacuum) | frozen 435.8 s < finite rate 461.9 s < shifting equilibrium 463.4 s |
| Native kinetics against Cantera (constant-volume reactor, 20 µs) | final T 3111.9 K in both, mass fractions within 6e-7 |
| Supersonic conical source flow (15° cone), grid refinement | second order (L1 error of ρ) |

**Limitations and run-time guidance**

* Inviscid: no boundary layer, no wall heat transfer, no flow separation, no turbulence, no
  condensed phase or real-gas effect. An over-expanded nozzle at a high back pressure (a 5 bar
  test cell) forms a Mach-reflection structure in the bell, with backflow along the wall, and the thrust
  oscillates; a real nozzle would separate upstream of the shock (Summerfield criterion), which the model
  cannot represent, and the quasi-1D normal-shock thrust is not a valid reference for it.
* Multi-gas contacts (cold fill or ambient air against hot products) and the mixing layer of the
  external region give floor / cap events and first-order retries with the conservative scheme (the
  run log counts them). Filling the nozzle and the ambient with a gas close to the products, or
  starting from the steady flow (`init`), avoids most of them.
* Cost: about 0.5–1 µs per cell and flow step for frozen flow, 1.2 µs with the equilibrium
  table, 2.5 µs with finite-rate kinetics (every 4 steps), on all cores. The step is about 1e-7 s on
  120 × 30 cells. A 2D start-up of a few ms takes about a minute, the same with the external region 2–4
  minutes, and a 3D run with the external region (about 30 000 cells) about 4 minutes. Plan the
  total time as cells × flow steps: shorten the run to the transient you need (a steady
  start for steady performance), coarsen the 3D grid first (10–14 radial cells), and check
  convergence on the 2D model.

## Gravity on fluids

The gravity of the Run Setup acts on the fluids by default; components switch it off with their gravity attribute.

| Fluid | What gravity does | Switch (default on) |
|---|---|---|
| CFD domain | Buoyancy of immersed bodies and FE parts (−ρ·V·g), natural convection in the correlation heat transfer, thermal (Boussinesq) buoyancy of the flow. Pressures are relative to the hydrostatic pressure. | `cfd_domain` **Gravity**; per solid `cfd_body` **Gravity** (walls, ducts); **Thermal buoyancy of the flow** |
| Refrigerant loop | Static head between components of different **Elevation** (default 0 m), in the dynamic Transient model only | `ref_compressor` **Gravity (static head)** |
| Peridynamic solid / liquid | Self weight | `peri_solid` **Gravity (self weight)** |

Gas networks and hydraulic actuators have no heights and ignore gravity.

## Refrigeration and heat pumps (real refrigerants)

Components of kind `ref_*` (library folder *Refrigeration & heat pumps*, physics filters *Fluids &
combustion* and *Thermal*, `omp/src/refrig/`) build vapor-compression cycles with real refrigerants
and phase change: **R-134a**, **R-744** (CO2, sub- and transcritical), **R-718** (water) and
**R-50** (methane), and the cryogens **R-728** (nitrogen), **R-732** (oxygen) and **R-702**
(hydrogen) for low-temperature cycles. The properties come from Cantera's pure-fluid equations of state
(`liquidvapor.yaml`), tabulated once per fluid (the properties need a build with Cantera).
Refrigerant interfaces (teal) carry the flow; the cycle runs in the Transient and the Static study.

* **A loop** is the ring of refrigerant interfaces from the *Refrigerant Compressor*'s discharge `out`
  through the high-side elements (*Condenser / Gas Cooler*, *Liquid Receiver*, the hot side of an
  *Internal Heat Exchanger*), exactly one *Expansion Valve*, and the low-side elements
  (*Evaporator*, *Suction Accumulator*, the cold side of the internal heat exchanger) back to the
  compressor's `in`. Every `out` goes to one `in`: loops do not branch. The compressor owns the loop
  and sets its refrigerant. A loop that is not closed, has no (or two) valves, or puts a receiver on
  the low-pressure side is an error with the component named.
* **Compressor**: ṁ = η_v·ρ_suction·V_d·n (constant or clearance volumetric efficiency), shaft power
  ṁ·(h₂ₛ − h₁)/η_is, part of it lost by the shell. Drive: a speed over time, a thermostat on a heat
  node (`sensor` interface, cut-in / cut-out temperatures in K) or a Chrono shaft wired to `shaft` (a
  motor or an engine belt), which it loads with its torque.
* **Condenser / Gas Cooler and Evaporator**: marched in segments along the refrigerant path with
  ε-NTU per segment, so the desuperheating, two-phase and subcooled / superheated zones follow from the
  conductance UA. The secondary side is an air or water stream entering at the temperature of the
  thermal node wired to `heat`, or a wall at that temperature (cold plate, cascade exchanger); with the
  interface open a temperature function is used.
* **Expansion Valve**: thermostatic (superheat at the evaporator outlet), fixed orifice / capillary
  tube (C_d·A) or high-pressure control (transcritical CO2).
* **Closures of the steady cycle**: the low pressure follows from the valve or a suction accumulator;
  the high pressure from a liquid receiver, a high-pressure control valve, or the compressor's setting
  (condenser outlet subcooling, or the refrigerant charge in the heat exchanger volumes).
* **Transient**: dynamic by default: every heat exchanger cell and vessel stores refrigerant mass and
  energy, with rated pressure drops, so the pressures equalize after a stop and the refrigerant migrates
  to the cold parts; the compressor attribute *Transient model* selects the quasi-steady cycle instead
  (Newton solve at every Run Setup step). The Static study is the steady cycle, iterated with the
  thermal network to a common state. Components of different **Elevation** carry the static head
  (switch off with *Gravity (static head)* on the compressor).
* **Results**: pressures, saturation temperatures, superheat, subcooling, quality, heat flows, mass
  flow, power, torque and COP per element, run metrics (mean COP, energies, duty cycle; the operating
  point of a Static study) and, in the **Curves** tab, the p–h and T–s diagrams with the saturation dome.
* **Examples** (topic *Refrigeration*): household refrigerator with capillary tube and thermostat
  cycling, transcritical CO2 heat pump water heater (optimum gas-cooler pressure, cases), CO2 / R-134a
  cascade freezer pull-down, electric A/C compressor driven by a DC motor on a shaft, and a
  −20 °C cold room (R-134a condensing unit with receiver and thermostatic valve; pull-down in
  ≈ 70 minutes, duty ≈ 56 %, mean COP ≈ 1.47 over 8 h with door openings) and a *room air
  conditioner*: two identical rooms on a summer day, cooled by an inverter compressor whose speed a PID
  controller sets from the room temperature (target `Refrigerant Compressor | rpm`) versus a fixed-speed
  compressor on an on/off thermostat (hot day, 24–36 °C outdoors; the PID output is limited to 900–4500 rpm,
  20–100 % of the maximum speed, as in real inverter units, and the PID *switches the compressor off* below that
  minimum, with hysteresis and 180 s / 60 s minimum off / on times, so the unit cycles at the small night load
  instead of over-cooling the room to 17.6 °C): 26 starts per day, mean COP 5.1 and
  4.7 kWh against 8.2 kWh (COP 2.9) for the thermostat unit. A PID-commanded speed of 0 stops the
  compressor exactly like the thermostat (quasi-steady: the pressures equalize at once; dynamic: through the
  valve's bleed area; the start-up lag applies again at the restart). The compressor has the
  optional `housing` interface (reaction of the shaft torque on its casing body, axis `housing_axis`); the
  channel *power input (shaft)* replaces *electrical power* when the compressor is shaft driven.

## CFD: lattice Boltzmann flow (`omp-lbm`)

Components `cfd_*` (library category *CFD (lattice Boltzmann and finite volume)*, example group *CFD (Lattice Boltzmann)*)
simulate fluid flow with [`omp-lbm`](../lbm/PROTOCOL.md) (`lbm/`, pure-Rust GPU lattice Boltzmann engine on CubeCL
`wgpu` for Metal / Vulkan / DX12 plus optional CUDA driver runtime, MIT OR Apache-2.0), an independent implementation from the published lattice Boltzmann literature (references in the top-level README). `omp-lbm` runs as a single standalone
helper executable driven step by step over a binary-safe pipe (protocol: `lbm/PROTOCOL.md`), configured at run time by `INIT`
(`D2Q9`, `D3Q19`, `D3Q27`; `FP32` or `FP16S`; `D2Q5`/`D3Q7` thermal
lattice; LES; VOF free surface; Lagrangian particles; multi-GPU and intra-GPU sub-domains). Build it with
`cargo build --release -p lbm --bin omp-lbm` (override search path with `OMP_LBM_DIR`). Verify GPU kernels across all
enumerated devices with `cargo run --release -p lbm --bin omp-lbm -- --selftest` (add `--require-device` to fail if zero
compute devices are present), inspect available devices with `omp-cli cfd-devices`, and check helper availability with
`omp-cli info --require-lbm`.

| Component | What it does |
|---|---|
| CFD Fluid Domain (`cfd_domain`) | Box of fluid whose bounds come from its bound 2D/3D Geometry Asset: 2D (D2Q9, x–y plane, FP32) or 3D (D3Q19, FP16S storage, Smagorinsky–Lilly LES); cells along the longest side; air / water / custom fluid; free stream U∞(t) along a direction; far-field, periodic or no-slip faces per axis; optional temperature field with Boussinesq buoyancy (gravity of the Run Setup) or a passive temperature field without buoyancy (`passive_t`); transported species (`species`); resolution of the field frames and volume output (the CFD result view chooses the plane it shows). `follow` (a body) moves the box with that body, and the far field then sees its velocity. |
| CFD Immersed Body (`cfd_body`) | Moving or fixed solid boundary: either the Geometry Asset/shape of the wired rigid body or FE part (`Wired body`), or this component's own bound 2D/3D Geometry Asset (`Geometry asset`, moving with `body` if wired). The fluid force and torque act on the wired body. The heat interface couples it to the thermal network: forced-convection correlation (Ranz–Marshall, Churchill–Bernstein, flat plate, with natural convection — Churchill–Chu — as a floor) from the flow speed sampled next to the body, solved implicitly in the network; or *resolved*: the fluid cells at the wall are held at the node temperature and the conduction into them is the heat flow. |
| CFD Rotor / Propeller (`cfd_rotor`) | Propeller or fan (blades, diameter, geometric pitch, hub, chord taper, thickness, sense of rotation). Default model: an **actuator disk** whose 12 annuli carry the thrust and swirl force of blade element theory (NACA 00xx polar with stall, Prandtl tip loss) computed from the axial and swirl velocity the lattice has at the disk; the opposite force acts on the fluid cells of the disk (`omp-lbm` volume force field), so the lattice resolves the slipstream and the induced inflow from ~10 cells across the diameter. Alternative: *resolved blades*, the generated propeller mesh re-voxelized as it turns (needs ≥ 100 cells across the diameter). It turns with the wired shaft and loads it with the aerodynamic torque; thrust, side forces and moments act on the mount body. Without a shaft its speed is rpm(t). Channels: thrust, torque, power, rpm, C_T, C_P, J, propulsive efficiency η (0 at static thrust), figure of merit, power loading T/P, side force, tonal noise per blade-passing harmonic (compact FW-H loading and thickness sources, optional floor reflection) with the Gutin far-field check, tonal OASPL, sound pressure signal. The `acoustic` interface (to the `boundaries` interface of an Acoustic Fluid Domain) makes the rotor the tonal source of a wave based model (see *Additional analyses and outputs*). |
| CFD Gas Inlet (`cfd_inlet`) | An opening on a face of the box (wired to a projected face/edge interface on the domain's Geometry Asset or positioned with `depth` source layers) through which gas enters the flow: the gas network wired to its `gas` interface delivers mass flow, total enthalpy and composition (an orifice, valve or pipe end, a combustor or reactor), or, with `gas` open, a given `flow`, `T` and `x_in`. Conserves mass, sensible enthalpy and species (see *Species, temperature and gas inlets*). |
| CFD Flow Probe (`cfd_probe`) | Velocity, speed, gauge pressure, pressure fluctuation (sound pressure), temperature and, with species, the mass and mole fractions `Y_<species>`, `X_<species>` and the mixture molar mass at a point. |

**Units and time stepping.** The cell size is Δx = longest side / cells. The reference speed U_ref (given, or the
largest of U∞, the rotor slipstream (actuator disk) or tip speed (resolved blades) at the top speed, and the buoyant velocity) maps to the lattice velocity u_lat
(default 0.1). The LBM time step is then Δt = u_lat·Δx/U_ref, the lattice viscosity ν·Δt/Δx², forces F_lat·ρΔx⁴/Δt²,
torques ×Δx, pressures ρ(Δx/Δt)²(ρ_lat − 1)/3. Each Run Setup step advances the lattice by Δt_study/Δt LBM steps;
moving solids are re-placed every `revox` LBM steps inside the step, with their velocities extrapolated; their
loads are the Galilean-invariant momentum exchange over the fluid links of their boundary cells (with the moving-wall
term), averaged over every LBM step, plus the momentum each re-placement takes from the fluid (the fluid content of
the cells around the body before and after, so fluid and body exchange momentum exactly), applied as the lattice
impulse of the LBM steps of each Run Setup step. A re-placement is mass-conservative: a covered cell takes exactly
the swept volume at the bounce-back's wall density 1 and a released cell gives it back, the rest goes to or comes from
the fluid cells around it (a closed box keeps its mass up to the change of the body's cell count). With heat transfer, the
volume force is the Boussinesq buoyancy alone, −g·β·(T − T0) (pressures relative to the hydrostatic state), so that
open far-field faces stay at rest. The same relative pressure leaves the hydrostatic load on solids out of the
momentum exchange: the buoyancy −ρ·V·g of every immersed body (at the centroid of its volume; FE solids: the
hydrostatic pressure on their faces) is added to its loads (channels `buoyancy x, y, z`; the force, drag and lift
channels are the flow forces). A 2D lattice is
one cell deep, so its loads and heat flows are per unit depth times the box's z size (the span).

**Startup ramp.** A flow switched on at once sends a pressure wave
of about ρ·c·U through the box (ten times the stagnation pressure and more at lattice Mach numbers), which the far-field
faces reflect for many acoustic transits. The domain's **Startup ramp time** (`t_ramp`, s; −1 = automatic, one acoustic
transit of the longest side √3·N·Δt, at most a tenth of the run; 0 = impulsive start) brings up the far field, the
initial flow (unless the free-stream velocity U∞(t) itself starts from zero, which is taken as the user's own ramp), the speed rpm(t) of rotors without a shaft, the fan pressure rise of porous / fan zones and the own mass
flow of gas inlets that does not start from zero with the quintic smooth step s = 10x³ − 15x⁴ + 6x⁵, x = t/t_ramp. The
fluid starts at rest and gets the uniform force ρ·U∞·ds/dt of that acceleration, so a uniform stream stays uniform and
the pressure rises without overshoot. Inlets fed by a gas network, rotors driven by a shaft and body motion are not
ramped. After the ramp the flow is that of the impulsive start, delayed by about half the ramp; force coefficients keep
the full free stream as their reference. A fluid that carries its weight on the lattice (free surface, or coupled
particles in a box closed along gravity) starts in hydrostatic equilibrium; its lattice pressure includes the
hydrostatic part, so a probe pair's `pressure difference` does not add ρ·g·Δh again (it does for the other lattices).

**Coupling.** One exchange per Run Setup step, staggered like the other networks (order in `Built::step`: circuit →
gas network → CFD → thermal network loads → Chrono → thermal network). Poses, velocities and shaft speeds at the start
of the step go to the lattice. The mean force, torque and heat sum of the step come back and act on the Chrono bodies
and shafts, and on the thermal network, during the step. CFD runs in the Transient study only. The 3D preview never
starts a helper.

**Fluid–structure coupling: closed bodies and light structures**. With the
detailed (immersed boundary) coupling, the load on a *closed* body (a solid, or a rotor blade mesh) includes the momentum change of
the fluid the body encloses, which the helper measures over the cells inside the markers at the start and the end of every
lattice call (channels *enclosed fluid force x / y / z*, included in the body's load). A light body therefore feels its own
trapped fluid as the added inertia it is, instead of the load being wrong when the body is lighter than the fluid it displaces.
Shells and beam lines have no enclosed fluid. A helper from an older build keeps the kinematic estimate and the model
check warns when the enclosed fluid is more than 0.8 times the body's mass.
The staggered exchange (one lattice call and one Chrono step per Run Setup step) is unstable for structures lighter than the
fluid they move (the added-mass effect). The run log estimates the added mass of every body (channels *added mass (estimate)*
in kg and *added-mass ratio* r = m_added/m, ×1.1 for FE parts; translation only, worst principal direction) and warns when the
staggered coupling cannot be stable: with the relaxation factor ω of `Load relaxation` (1 by default) the condition is
ω(1 + r) < 1.6. Typically this means bodies with ρ_s ≲ ρ_f (a light flag in water or a dense gas). Lowering `Load relaxation` is no
cure on the lattice (it lags the loads and excites acoustic modes of the box): raise the domain's **Coupling iterations**
(`fsi_iter`, default 1 = staggered) instead, 4 to 8 being a good limit. With `fsi_iter` > 1 the step is strongly coupled:
Chrono and the lattice are saved at the start of the step and both are repeated with corrected interface velocities (Aitken
relaxation when only rigid bodies take part, IQN-ILS once an FE part does, starting from the predictor 2uⁿ − uⁿ⁻¹ and the
relaxation 1/(1 + r)) until the relative residual of the interface velocities (what the fluid saw against what the structure
reached, scaled by the structure's speed plus the reference speed) falls below **Coupling tolerance** (`fsi_tol`, default
1e-3); a step that reaches the limit first is accepted with a warning. `Load relaxation` is not used then. Typically 2 to 4
iterations are needed, and the run time grows about with the mean number of iterations (channels of the domain: *coupling
iterations*, *coupling residual*); the lattice is kept twice on the device. Keep `fsi_iter` at 1 for heavy bodies, where it
only costs time. The *Turek–Hron style flag* example (`cfd_flag_2d`) has the two cases: a flag of 300 kg/m³ staggered and one of 30 kg/m³ with
`fsi_iter` 8. **Limits** (the model check or the run refuses them): a box that follows a body, CFD inlets, transported
species, the passive temperature and reactions, rotors, bodies with heat transfer, contacts in the Chrono model, vehicles,
peridynamics and particle clouds, and voxelized (simplified) bodies that move (use the detailed coupling). The thermal network, gas networks, circuits and
controls run once per step, around the loop and not inside it.

**Species, temperature and gas inlets**. A domain can carry the mass
fractions of up to 16 species of the Gas Setup's mechanism (`species`, names as in the mechanism, e.g. `CO2, H2O, O2`;
`y_amb`: the mole fractions of the fluid that fills the box and enters through far-field faces, empty: the oxidizer of the
Gas Setup; `sc`: the Schmidt number, D = ν/Sc, default 0.7). The rest of the mixture (for example N₂) is lumped. The
composition is frozen unless `reaction` burns the fuels in every cell (global one-step per fuel, Westbrook–Dryer or Cantera-calibrated rates, heat into the fluid temperature; constant-density lattice, so for low heat release). Reactions that compete for a limited reactant (O₂ of several fuels) share it in proportion to their demand within each substep, so a cell never runs out of it and the result does not depend on the order of the reactions in the list; all species share
one diffusivity, so ΣY = 1 is kept. The scalars are transported by finite volumes along the links of the lattice with the
lattice's own mass fluxes (a flux-limited, bounded scheme: the mass of every species is conserved to round-off, in the
scratch-build checks of the helper to 4e-6 … 3e-5 of the injected mass; no subgrid diffusion, so at high Reynolds numbers the limiter's numerical diffusion is all the
mixing the unresolved scales get). `passive_t` (domains without the temperature lattice) carries the temperature as such a
passive scalar: bounded at any Péclet number, thermal diffusivity k/(ρ·c_p), adiabatic walls, no buoyancy; use it for forced
convection at high Reynolds numbers, where the temperature lattice of *Heat transfer and buoyancy* needs a very fine lattice
(its relaxation time tends to ½) and use that one when buoyancy or resolved wall heat transfer is needed. **The heat that a
`cfd_body` with a correlation heat transfer takes from its thermal node now enters the fluid** next to the body (the temperature
field of the domain, either kind; without one it goes to the free stream at the fluid temperature), one study step later, so bodies
downstream see the warmed fluid; the body channel *heat into the fluid* reports it.

**Temperature scale and heat coupling** (helper protocol `heat=2`). The lattice
temperature is θ = 1 + (T − T0)/`t_span`. `t_span` (*Temperature scale*, K) defaults to 0 = **automatic**: the largest temperature
difference to the fluid that is known before the run (wall temperatures of heated bodies, thermal nodes wired to them at their
start values, inlet gases, the burnt ambient mixture of a `reaction`), in 2D that difference itself, in 3D a third of it, at least
50 K when thermal nodes or gas networks take part (only their start values are known) and 50 K when nothing is known. The log
gives the chosen scale and where it comes from (`temperature scale … K (automatic: … reaches … K from T0)`). The 3D lattice stores
its temperature in 16-bit floats, which overflow at 8 × the scale from T0: a given scale is raised to a quarter of the largest
known difference (logged), and during the run a temperature beyond 4 × the scale (an end of a wall temperature ramp, an
inlet's equivalent temperature, a probe) gives a warning once and beyond 6 × stops the run with the scale needed. A smaller
scale resolves small differences better; set it by hand when the temperatures only appear during the run. The same scale gives
the automatic reference speed its buoyancy estimate, and the jet speed of inlets with their own flow counts in it.
*Energy bookkeeping*: a wired body hands its node to the lattice as a Robin condition (a coupling conductance from the wall
layer and the transient conduction into the fluid) over each Run Setup step and pays what the implicit estimate got wrong in the
next step (a running debt, channel *coupling energy pending*), so every joule that leaves the node enters the lattice, and the
node stays stable for any node capacity and step (Δt·G/C up to 2000 in a prototype). Backflow that a gas network
draws through an inlet is clipped as before, now with a one-time warning and the channel *backflow not taken from the box* (kg).
New result channels: bodies, *approach temperature* (K, sampled upstream with the approach speed; the film coefficient of
*Resolved* bodies is relative to it) and, for bodies wired to a thermal node, *coupling energy pending* (J); domain, *heat
content of the fluid* (J, thermal lattice, refreshed at the result frames); inlets, *backflow not taken from the box*. The
body channel *heat flow* is the power over the lattice time of the call, which does not jump with the number of LBM steps
a Run Setup step needs. `TWALL id off` of the protocol switches a heated shell off; any finite temperature is valid.

*CFD Gas Inlet*: the lattice fluid keeps the constant density ρ of the domain (Boussinesq). In every Run Setup step the lattice
receives exactly the mass ṁ·Δt the gas network delivers (spread over the source cells behind the opening), the sensible enthalpy
ṁ·(h(T_in) − h(T₀)) as heat (carried as the equivalent lattice temperature T₀ + (h(T_in) − h(T₀))/c_p), the mass fractions of
the species, and the jet momentum ṁ·u with u = ṁ/(ρ·A). **The constant-density limit:** a hot jet therefore enters with its mass
flow, so its velocity is ṁ/(ρ·A) instead of ṁ/(ρ_gas·A) (about 6 times lower for 1700 K flue gas) and its enthalpy appears
as a temperature that differs from the gas temperature when c_p of the gas differs from that of the fluid; mass and enthalpy are
right for the mixed-out flow downstream, not for the jet core. The formation enthalpy of the composition stays with the species.
To the gas network the inlet is a reservoir at the ambient pressure of the Gas Setup plus the lattice gauge pressure in front of
the opening; backflow is not taken from the lattice. Put the opening on a no-slip face, and give the domain a temperature field
(thermal or passive) to carry the enthalpy (otherwise the model check warns). Channels of the inlet: mass flow into the box, sensible
heat flow into the box, gas temperature, equivalent temperature, jet velocity, opening area and `Y_<species> of the gas`; of the domain:
`<species> mass flow out of the box`, `heat flow out of the box`, `heat into the fluid`.
**Memory and cost:** every transported scalar (a species or the passive temperature) needs 8 bytes per cell of device memory plus 6
bytes per cell in all, and about as much work per LBM step as a fifth of the lattice (measured on an Apple M4 Max, 112 × 40 × 30
D3Q19: the passive temperature costs +80 % of the run time, four species plus temperature a factor of 5.3); keep the list of species short.
The species code is written but, as of this note, has not been run in the product build: its checks are the listed test
`tests/cfd_species_inlet_balance.rs` (a duct with an inlet: the outflow of the inlet's species equals ṁ·Y and the heat outflow
the sensible heat inflow within 2 %) and the examples.

**Acoustics.** The rotor's *sound pressure* (Gutin tones at the microphone of the rotor) and the probes' *sound
pressure* are ordinary `Pa` channels: they play in the Audio tab and are sources of acoustic models built on the map
(Acoustic Point Source → *Study output channel (Fourier transform)*, see the propeller example). The lattice Boltzmann
method is weakly compressible with a lattice speed of sound, so probe fluctuations are near-field hydrodynamic
pressures, not far-field sound.

**Results.** The CFD tab shows the flow field of each domain at the shown frame, or its mean over the second half of
the run: speed, the velocity components, gauge pressure, vorticity, temperature or, group *Species*, the mass and mole fractions of the transported species and the mixture molar mass (the 3D animation offers the same quantities on slices, isosurfaces and point clouds), with solids, velocity arrows or
streamlines, the probes with their values, a color bar and a read-out under the pointer. Below it, the quantities
checked in the tree (any channel of the domain's bodies, rotors and probes; the main loads are checked first) over time,
one plot per unit, with a cursor at the shown frame. The Animation tab draws the domains in 3D with the rest of the
model: box outlines, the bodies, rotors and probes at their poses, any number of slices (the output plane at full
resolution or x / y / z planes anywhere, each with its own quantity, smooth-shaded, with a read-out under the pointer),
an isosurface or point cloud of a quantity, and streamlines, velocity arrows and tracer particles throughout the volume.
*Body surfaces* colors the immersed bodies (their own shapes or the wired rigid bodies), resolved rotors and coupled
flexible FE parts by a quantity of the fluid on their surface (gauge pressure by default; any slice quantity), sampled
half a volume block off the wall, with its own legend scaled to the flow at the walls over the run (start-up excluded)
and a read-out under the pointer; flexible parts of the detailed coupling show the pressure the fluid exerts on them.
Thin parts (blades, plates thinner than a volume block) show the same value on both sides.
The volume comes from the domain's *Volume output* (3D: the box box-filtered to about `vol_cells` blocks per result
frame, 16-bit in memory and in the file; a 2D lattice is its own volume). Saved results store the field planes compactly (16-bit quantized,
delta-coded, base64). Metrics: means over the second half of the run (thrust, torque, power,
figure of merit, OASPL of rotors; drag, lift, C_d, C_l, heat flow of bodies, and *mean lift/drag ratio L/D (second half)*,
the ratio of the mean lift to the mean drag, not the mean of the noisy instantaneous ratio). Bodies also have an
instantaneous *lift/drag ratio L/D* channel (0 while the drag is negligible).

**Probes.** A *CFD Flow Probe* with `ref_probe` (the name of another probe of the domain) adds the channels
*pressure difference* (this probe minus the reference, including the hydrostatic part ρ·g·Δx the lattice leaves out: the
pressure drop of a channel or filter) and, with heat transfer on, *temperature difference*. The helper protocol has a
`BUDGET` diagnostic command (Σρ and Σρ·u of the lattice, see `lbm/PROTOCOL.md`).

**Examples** (*CFD (Lattice Boltzmann)*): Kármán vortex street behind a cylinder (Re = 100, St ≈ 0.16–0.17, C_d ≈ 1.3–1.4,
16 cells across), vortex-induced vibration of a spring-mounted Chrono cylinder (lock-in at ≈ 2.55 Hz, amplitude ≈ 0.4 D,
mean C_d from ≈ 1.45 to ≈ 2.05), a soft flag behind a cylinder and a flexible carbon-epoxy wing at 5° (detailed immersed
boundary fluid–structure coupling), heated cylinders in cross-flow (resolved vs. Churchill–Bernstein correlation heat transfer
with the thermal network), natural convection from heated cylinders in still air (resolved h ≈ 10.5 W/(m²·K) against Morgan's
correlation and Churchill–Chu, which differ by 15 % at Ra ≈ 3100),
a fan-cooled heat sink in a closed-loop duct (periodic along its axis like a recirculating wind tunnel; actuator-disk fan,
2000 and 4000 rpm cases: throughflow ≈ 1.25 and ≈ 2.4 m/s), ignition of reactive particles in a hot gas
stream (Arrhenius kinetics vs. convective cooling, flow-speed cases), thermal runaway of air-cooled Li-ion cells after an
internal short (SEI and cathode decomposition reactions, propagation through the holder), three 3D examples that couple the
Cantera gas network and a thermal node to the CFD body (the body is cooled with the film coefficient of the local 3D flow;
topic *Reactive heat transfer*: `cfd_chem_reactor_wall_3d`, a stirred H₂–air reactor (GRI-Mech 3.0) with a flow-cooled shell
and cases at 1.5 and 5 m/s; `cfd_chem_combustor_hx_3d`, a methane combustor (Cantera equilibrium) feeding a three-pass
finned-tube heat exchanger in a duct; `cfd_chem_thermal_explosion_3d`, a heated H₂–air vessel whose ignition is decided by the
cooling flow, cases 1 m/s and 6 m/s; the expected values in the example descriptions are hand estimates), a propeller thrust stand
(shaft motor, load cell, C_T / C_P / figure of merit, rotor tones radiated with WBM), and an electric quadcopter take-off
(battery, four ESCs with FOC, PMSMs, rotor shafts, airframe on a launch pad, four actuator-disk propellers in a lattice
that follows the drone, motor housings cooled by the propeller wash). The 3D examples want a GPU. Validation (skipped
without `omp-lbm` and a compute device): `tests/cfd_cylinder_strouhal.rs` (St, C_d), `tests/cfd_free_decay_added_mass.rs`
(moving-body forces: added-mass frequency and damping of a cylinder oscillating in still fluid),
`tests/cfd_actuator_disk_momentum.rs` (rotor inflow vs. momentum theory), `tests/cfd_natural_convection.rs` (buoyant
plume, correlation Nusselt number vs. Churchill–Chu, resolved vs. Morgan) and the other `tests/cfd_*.rs` files listed
in the test index. `tests/all_demos_run.rs` runs the CFD examples only with `OMP_RUN_CFD=1`.

**License.** `omp-lbm` (`lbm/`) is part of OpenMultiPhysics and is licensed, like the rest of it, under MIT OR Apache-2.0.

## Chemistry (Cantera)

Components of kind `chem_*` (library folder *Chemistry (Cantera)*, physics filter *Chemistry*,
`omp/src/chem/`) are stand-alone chemistry, mixture and transport studies in the spirit of
Cantera's own examples. Each carries its own mixture (mechanism, fuel–air at an equivalence ratio,
air, burned products or explicit fractions; temperature, pressure) and runs on its own: a model of
`chem_*` components needs no Chrono system and ignores the study type. They combine only with heat
transfer components, through the `heat` interface of the Reactor Time History (see below); the other
chemistry components have no interfaces (they have no volume that exchanges heat or mass). Sweeps give x–y curves (new **📉 Curves** results tab: curves
grouped per quantity, log axes per plot, cases overlaid, CSV export, shown by the MCP summary);
the reactor gives time histories (Plots tab).

* **Equilibrium Sweep**: Cantera equilibrium versus equivalence ratio, temperature or pressure:
  HP (adiabatic flame temperature), TP (composition at a given state: dissociation of air or of
  combustion products), UV (constant-volume explosion temperature and pressure); curves of T and
  the mole fractions of chosen species. Without Cantera: complete combustion, no dissociation.
* **Mixture Properties**: ρ, cp, cv, h, s, molar mass, γ and speed of sound versus temperature,
  frozen or at chemical equilibrium (equilibrium cp by finite difference of h).
* **Transport Properties**: μ, λ, ν, α, Pr and mixture-averaged diffusion coefficients and Lewis
  numbers of chosen species versus temperature.
* **Ignition Delay**: constant-volume or constant-pressure auto-ignition delay (steepest
  temperature rise) versus initial temperature, optionally against 1000/T (Arrhenius plot), with
  the apparent activation energy as a metric.
* **Laminar Flame Speed**: freely propagating premixed 1D flame (Cantera, mixture-averaged
  transport) versus φ, unburned temperature or pressure, with the adiabatic flame temperature.
* **Reactor Time History**: constant-pressure or constant-volume reactor (adiabatic by default): T, p, ρ, the heat
  release rate and the mole (`X_<species>`) and mass (`Y_<species>`) fractions of the chosen species versus time; the
  ignition time (steepest temperature rise), final temperature and pressure are metrics. The wall exchanges heat
  h·A·(T_wall − T) (attributes `wall`, `h_wall`, `a_wall`, `T_wall`; `v` is the volume at the start, which fixes the mass and so the
  heat capacity the gas brings to the exchange). Without a wire, *Heat transfer* holds the wall at the fixed `T_wall`. With the **`heat` interface**
  wired to a node of the lumped thermal network (a shell, a cooling jacket, a heat sink: a Thermal Mass, a Conduction to a heat sink),
  the model runs as a **Transient study** with the study step and end time (`t_end` and `n_out` are not used then): the node's
  temperature is the wall temperature, h·A applies even with *Adiabatic* chosen, and the heat the gas loses enters the node; the
  energy balance closes exactly (the energy that the linearized exchange leaves over is carried to the next step), so the heat
  lost by the gas is the heat gained by the node. Extra channels: `wall heat flow` [W] (heat into the gas, negative when it
  cools) and `wall temperature` [K]. At most one reactor per model. The **Pathways** sub-tab of the *Chemistry* results tab draws
  **reaction-path diagrams** per element (C, H, O, N, …, from Cantera's `ReactionPathDiagram`): the net flux of the element's atoms
  between species, at the ignition, at the peak of the heat release and at the end of the run (edge width and color by flux, node size by
  the flux through it, node color by mole fraction; the flux threshold is adjustable). The Histories tab also shows mass fractions
  of the reactors of the gas network (`gas_volume` / `gas_cylinder` with kinetics: channels `Y <species>` next to `X <species>`).
* **Examples** (topics *Equilibrium*, *Thermodynamic properties*, *Transport properties*,
  *Ignition*, *Flames*, *Reactors*): CH4–air flame temperature and equilibrium composition
  (HP and UV), dissociation of air up to 6000 K, thermodynamic properties of air (frozen and
  equilibrium), transport properties of air, ignition delay of H2 and CH4 (Arrhenius plot),
  laminar flame speed of CH4–air and H2–air versus φ, a constant-pressure H2–air reactor, and the same reactor in a
  heat-sink shell (`chem_reactor_cooled_shell`: ignition at ≈ 90 µs to ≈ 2700 K, then the gas gives its heat to a 100 J/K
  Thermal Mass with the time constant m·c_p/(h·A) ≈ 0.03 s; the heat lost by the gas equals the heat gained by the shell).
  All but the equilibrium and frozen-property studies need Cantera (`scripts/build_cantera.sh`).
* **Engine control** (`gas/engine.rs`): spark-ignition engines are built from
  * **Throttle Body** — butterfly valve, A = (π d²/4)(1 − cos θ / cos θ₀) + idle bypass, position
    from a time function or the ECU through a first-order actuator (drive-by-wire);
  * **Fuel Injector** — timed by the cylinder wired to its `cyl` interface: pulse width = fuel mass /
    static flow ending at the end-of-injection angle; port injection into the runner with a wall
    film (x–τ: transient lean / rich excursions on tip-in / tip-out) or direct injection;
  * **Spark Plug** — with the cylinder combustion model *Spark ignition*: the spark fires at the
    advance, the flame starts after an ignition delay and burns by a Wiebe law whose duration grows
    for lean / rich mixtures (laminar flame speed) and mildly with speed; mixtures outside φ =
    0.5…1.7 misfire; knock: Livengood–Wu integral of the Douaud–Eyzat auto-ignition delay of the
    end gas (octane number of the cylinder), with the knock onset angle;
  * **Engine Control Unit** — sampled every study step: speed from its cylinders, manifold
    pressure / temperature from the `map` sensor, exhaust λ from the `lambda` sensor;
    drive-by-wire throttle from the pedal with idle-speed PI control; speed-density fueling
    (volumetric efficiency table × manifold density × displacement) at a target φ with
    closed-loop λ trim, rev limiter and deceleration fuel cut-off; spark advance constant or a
    speed table with load correction plus an offset for timing studies. Channels: engine speed (rpm), pedal,
    throttle command, MAP, spark advance, fuel per cycle, pulse width, λ, trim, fuel cut.

  Examples: inline-four with ECU (idle → tip-in → rev → lift-off), cross-plane V8 with dual
  exhaust (bank burble, throttle blip), a spark timing sweep over six cases (MBT, peak pressure,
  knock), and the exhaust system driven by a running single-cylinder engine.
* **Flow view** (🌀 Flow tab, `gas/viz.rs`, `app/flow.rs`): the network drawn on the model-map
  layout with its geometry. Pipes are shaded tubes whose width follows the real diameter / area
  profile (tapers, horns, mufflers), colored cell by cell by pressure, acoustic pressure
  (p − time mean), temperature, velocity, Mach number, density or a reported species, with
  chevrons that move at the local gas velocity. Volumes appear as vessels (with a flame while
  they release heat), annular ducts as rings with the detonation front marked, and engine
  cylinders as a cutaway with piston, rod, crank and poppet valves at their true lift. Valves and
  orifices show their opening, nozzles a thrust plume, compressors and turbines a rotor turning
  with their shaft, and microphones their level. Hover for cell / component values; click a pipe
  for its profile along x (with the min / max envelope of the run) and its x–t wave diagram. Components with a known
  geometry (the wall contour of a nozzle such as the rocket nozzle, a duct with a varying cross-section) are drawn **to scale** inside their
  box on the map, with the true contour and equal scaling in x and r, colored cell by cell; the *Shaped components* switch
  returns to the **schematic** tubes (diameters in proportion, lengths not), and the **detail view** (button, or double-click the
  component) shows the selected one alone at full size with labelled stations, a length scale bar and a read-out of x, r, A/A_t and
  the shown quantity. Very
  short runs play in slow motion. The cylinders are drawn to scale, with one scale for all of them
  (the largest bore sets it, stroke and the other bores follow), and the gas of a cylinder is colored
  on its own range with a legend at the bottom right, so combustion pressures and temperatures do not
  saturate the pipe colors (the *cylinders on their own color range* option; off, the cylinders use
  the pipe scale). The port channel of a valve is tinted by the valve opening, and the cylinder
  shows the present stroke (intake, compression, power, exhaust; compression and expansion for a
  two-stroke cycle) with its crank angle, pressure and temperature. Click a cylinder (or open its
  node in the tree) to plot its pressure, temperature, volume, piston position, valve lifts, burned
  fraction and heat release rate.
* **Engine tab** (`app/engine_view.rs`): shown for transient gas runs with
  *Engine Cylinder* components. The tree picks the cylinders (several overlay in the plots) and the
  cycle: the last complete one, the one under the playback frame, or a number. Plots: the **p–V
  diagram** (with a log–log option, in which the compression and expansion strokes of a polytropic
  process are straight lines, and the other cycles optionally faded behind); pressure, temperature,
  heat release rate, burned fraction (with CA10 / CA50 / CA90) and valve lifts over the crank angle of
  the chosen cycle; the indicated torque and the engine speed over time; and IMEP and peak pressure
  from cycle to cycle. A table above the plots lists, per cylinder and for all cylinders together,
  IMEP, indicated work, power, indicated and fuel efficiency, peak pressure with its angle, and the
  burn angles CA10, CA50, CA90 and the 10–90 % burn duration. Everything is derived from the recorded
  states and the *indicated torque* channels: work is the trapezoid sum of p·dV over a complete cycle,
  IMEP the work over the displacement, power the work over the cycle time and the indicated efficiency
  the work over the heat released, so their accuracy follows the output interval of the run (the view
  hints when a cycle has few samples).

## Audio from acoustic results

Every run with acoustics can be listened to (🔊 Audio tab, `audio.rs`; headless:
`omp-cli audio <saved.ompr | demo | model.json> [out_dir] [--source TEXT] [--seconds S]
[--speed X] [--from T] [--excitation impulse|white|pink|sweep|harmonic] [--f0 HZ] [--rate HZ]
[--calibrated PA] [--dry] [--variation PCT] [--noise-db DB] [--room PCT]`; without an output folder
it lists the sources):

* **Time signals.** Gas network pressures (microphone sound pressure, pipe probes and ends,
  cylinder and plenum pressures) are recorded at *every study step* when it is finer than the
  output interval (e.g. 50 kHz for the engine examples), and every other pressure channel at the
  output interval. They are band-limited resampled (windowed sinc) to 22–96 kHz with a playback
  speed (slow motion lowers the pitch: detonation waves become audible), a start time (skip the
  start-up), a high-pass and a normalized (−1 dBFS) or calibrated level (full scale in Pa, so
  different signals keep their relative loudness). Simulations are short, so a clip is lengthened
  with **whole cycles** of the steady end of the signal (period from the autocorrelation; seamless,
  picked at random among the last cycles); a signal that is not periodic (a decay, a single event)
  plays once instead of repeating its transient. Microphones give the radiated sound; the other
  pressures are inside ducts and volumes (not what a listener hears), which the source list says.
* **Rotor tones.** A CFD rotor with a microphone gives its tonal noise as one synthesized track, named *sound pressure, tonal
  noise (steady loading + thickness, no broadband)*: at the end of the run the tones of the blade passing harmonics (up to
  20 kHz) are evaluated at the audio rate from the loads and shaft speed of every CFD exchange, so a speed ramp sweeps the
  tones in frequency with continuous phase (the coarse *sound pressure* channel at the output interval is then not offered). It carries no
  broadband, unsteady-load or turbulence noise; the *Realism* step does not add synthesized flow noise to it.
* **Realism.** The simulation contains the deterministic pulsation and wave dynamics up to the
  frequency its grid resolves (about c / (10·Δx): ≈ 2 kHz for 2 cm cells, shown with each source;
  finer cells give more), but not turbulence, cycle-to-cycle variation or the surroundings. With
  *Realism* on (default; `--dry` turns it off) these are synthesized and added, and each clip's note
  lists what was added: cycle-to-cycle variation of strength and duration (default 3 %), broadband
  turbulent flow noise (250 Hz – 4 kHz) following the envelope of the pulses (default −12 dB re
  signal), and small-room reflections (default 20 %). The harmonic tone of frequency responses gets
  a slowly wandering fundamental and cycle variation.
* **Frequency responses.** Acoustic spectra (sound pressure amplitudes, SPL of gas networks and
  WBM analyses, transmission loss, sound power level) become a filter: minimum phase from the
  magnitude (real cepstrum) unless a phase spectrum is available. The filter is excited by an
  impulse (a tap), white or pink noise, an exponential sine sweep, or a harmonic tone (fundamental
  and harmonics, e.g. an engine firing order).
* Clips play through the system player (afplay on macOS; pw-play / paplay / aplay / ffplay on
  Linux; the .NET sound player on Windows), so no audio library is linked, and they can be saved
  as 16-bit WAV files: one at a time, or all sources of a case at once.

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
  expected values until `tests/cfd_rotor_wbm_tones.rs` has run: the WBM free field within 0.5 dB of the direct FW-H harmonics, the on-axis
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

**Import.** The control block [`ctl_fmu`](#control-blocks-ctl_) (FMU, Co-Simulation) runs an FMU in the signal graph: up to six wired inputs set Real variables, up to six outputs return Real variables, the start values and string parameters are given as `name=value; name=value`. At every sample the block gives the FMU the inputs of that instant, advances it by the time since the previous sample and returns the outputs at the new time; *Communication step* > 0 steps it less often. The loader is pure Rust (no FMI Library). A relative file name is looked up in the working folder and in `OMP_FMU_DIR`; `builtin:lag1` is a built-in first-order lag for trying the block out. Example: `ctl_fmu_actuator_lag` (analytic check). Python: `pyomp/README.md`.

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

A WebAssembly module must export `memory`, `omp_abi_version` (returns 1) and `omp_alloc(n)` (8-byte aligned address with room for `n` doubles, 0 to refuse), plus the entry points it implements; its state lives in its own memory. A module is a `.wasm` file, WAT text (`.wat`, no toolchain needed), or a built-in: `builtin:pi` (PI controller with parameters `kp, ki, u_min, u_max`, inputs set-point and measurement) and `builtin:physics` (Arrhenius property law, Dittus-Boelter `h`, Blasius / laminar friction, Gaussian source, RMS KPI; the header of `omp/src/usercode/examples/physics.wat` lists its parameters). A relative path is looked up in the working folder, then in `OMP_USERCODE_DIR`. The guest-side SDK (Rust `no_std` template, C header) and a how-to are in `omp/src/usercode/sdk/README.md`.

**Sandbox.** The WebAssembly backend (the pure-Rust `wasmi` interpreter) gives a module no host functions at all: no files, network, clock or environment, and a module that imports anything is rejected at load. Limits per instance: fuel (about one unit per executed instruction) of 10 million per call by default (`ctl_wasm`: *Fuel per step*; a runaway loop ends with a "fuel exhausted" error, the same model always stops at the same instruction), 16 MiB of linear memory, at most 2^20 doubles per call. Traps (out-of-bounds access, division by zero, `unreachable`, stack overflow), non-zero statuses and non-finite results stop the run with a message naming the module and the entry point. Every instance has its own store, so cases that run in parallel share no state. The model check loads the modules of material laws and correlations and reports modules that cannot be loaded or return non-finite or non-positive values.

**Native plugins.** A shared library (`.so` / `.dylib` / `.dll`) with the same entry points and real `double *` pointers (no `omp_alloc`) runs with the privileges of the process: it is not sandboxed and the fuel and memory limits do not apply. It is only loaded with `OMP_ALLOW_NATIVE_USERCODE=1`.

**Custom friction and heat transfer correlations (hydraulic pipe).** A `hyd_pipe` takes its Darcy friction factor and its film coefficient from a module. Set *Friction factor* (`corr`) to *User code (omp_friction)* and name the module in *Friction module* (`friction_module`): `omp_friction` gets `[Re, ε/D]` and returns `f`; it replaces the correlation at every Reynolds number, so it must also return 64/Re in the laminar regime. Set *Film coefficient* (`htc_model`) to *User code (omp_htc)* and name the module in *Heat transfer module* (`htc_module`): `omp_htc` gets `[Re, Pr, k, D, L/D, μ_bulk/μ_wall]` (SI) and returns `h` in W/(m²·K), replacing Nu·k/D (*Heat transfer multiplier* `h_mult` still scales it). `friction_params` and `htc_params` are the numbers passed to `omp_init`; `builtin:physics` supplies a Blasius friction factor and a Dittus-Boelter `h` as examples. The module is checked when the model is validated (it must load and return finite, positive values over Re = 1 ... 10⁶); a module that fails during the run stops it with the error of the module.

Example: `ctl_wasm_pi_thermal` (a WASM PI controller against the analytic response of a thermal mass).

## Bearings (`bearing_rolling`, `bearing_journal`)

Bearing force elements between a shaft or inner ring (interface A) and a housing or outer ring (interface B). Each is a force law in the load frame (z along the bearing axis) that Chrono applies as a body-body load with a numerical Jacobian, so it contributes stiffness and damping matrices and needs a direct solver or ADMM (not BB / APGD / PSOR).

* **Rolling Bearing** (`bearing_rolling`): types deep groove ball, angular contact ball, cylindrical roller and tapered roller; 5 degrees of freedom (radial, axial, tilt). Hertzian ball contacts (Q = K δ^1.5) or roller line contacts (Q = K δ^(10/9)) are summed over the *Number of rolling elements*, with radial clearance (diametral), nominal contact angle, load zone, groove conformity (balls) or effective roller length, and contact stiffness from Hertz / Palmgren theory (or *Contact stiffness override*). *Elements move with the cage* makes the elements orbit at the cage speed (1 - D cos α / d_m)/2 of the shaft speed, which gives the varying compliance at the ball-pass frequency. A lubricant viscosity above 0 adds the minimum film thickness of the most loaded inner-race contact (Hamrock-Dowson for balls, Pan-Hamrock for rollers). Deep groove bearings carry axial load in both directions, angular contact and tapered bearings in the +axis direction only, cylindrical roller bearings radial load only. Channels: radial force Fr, axial force Fa, forces and moments in the bearing frame, max element load Qmax, loaded elements, radial / axial displacement, max contact pressure, min film thickness, speed (rpm).
* **Journal Bearing** (`bearing_journal`): plain hydrodynamic bearing, oil-film force of the Reynolds equation for the moving journal, so film stiffness, damping, attitude angle and oil whirl follow. *Film model*: Short bearing (Ocvirk closed form with the Gümbel π-film, for L/D up to 0.5, fast) or Finite length (Reynolds equation on a grid with the Reynolds cavitation condition, any L/D, slower; the model check warns for L/D > 0.5 with the short model). Optional axial and tilt support stiffness and viscous friction torque. Channels: radial force Fr, forces in the bearing frame, eccentricity ratio, attitude angle, min film thickness, Sommerfeld number, friction torque, power loss, speed (rpm).

The rolling bearing reports the radial and axial load and the speed that the L10 life monitor `ctl_life_bearing` needs (see *Fatigue, life and reliability monitors*). Examples: `bearing_ball_rotor` (rotor in deep groove bearings, Hertz load zone), `bearing_journal_rotor` (rotor in short journal bearings), `life_gearbox_bearing_l10`.

## Sensors (`sens_imu`, `sens_gps`, `sens_camera`, `sens_lidar`)

Chrono::Sensor components on a rigid body: wire `body` to the body that carries the sensor and set the *Mounting position* in the body frame (camera and lidar also *Mounting yaw* and *pitch*, positive pitch points down). All need a Transient study. Sensors sample at their rate, at most once per study step, and hold the value between samples.

| Sensor | Reads | Channels |
|---|---|---|
| IMU | accelerometer: specific force of the sensor point a - g [m/s²] (at rest on a support +g up, in free fall zero); gyroscope: angular velocity in the body frame [rad/s]; Gaussian noise `acc_noise` / `gyro_noise` from a seeded generator | acceleration x / y / z, angular velocity x / y / z, sample time |
| GPS | latitude / longitude [deg] and altitude [m] of the sensor point on a spherical Earth (R = 6 371 000 m) about the reference (`lat0`, `lon0`, `alt0`), model x = east, y = north, z = up; Gaussian position noise | latitude, longitude, altitude, east, north, up, sample time |
| Camera | colour (RGBA) or depth image, resolution, horizontal field of view, a white point light at *Light position* | colour: mean red / green / blue, darkest and brightest luminance, frames; depth: mean, nearest, farthest depth, valid pixel fraction, frames |
| Lidar | `h_samples` x `v_channels` ranges over the horizontal field of view and vertical angle range, up to the maximum distance; scan axis along the body z axis | returns, mean / nearest / farthest range, mean intensity, scans |

The IMU and GPS readings are also outputs of control-signal interfaces (`ax` ... `wz`, `lat` ... `up`) that can be wired to the inputs of control blocks. Camera and lidar need a Chrono built with a ray-tracing backend (Metal on macOS, OptiX or Vulkan; the model check names the missing option) and render the **rigid bodies only** (box, sphere, cylinder, ellipsoid, hull and mesh shapes): FE parts, particle clouds and point masses are invisible to them and the model check warns when the model has any. Only the summaries above are stored; the images and point clouds are not kept and there is no viewer for them yet. Example: `sens_imu_gps_spring_mass`.

## Hydrodynamics of floating bodies (`hydro_body`)

The Hydrodynamic Body applies waves and water forces to the rigid body wired to its `body` interface, by linear potential-flow theory in the time domain (Cummins equation, Chrono::FSI-TDPF / HydroChrono):

F = F_hydrostatic + F_excitation(t) + F_radiation(t), with F_hydrostatic = -C_hs·x, F_excitation = Re[Σ X(ω_k, β) A_k exp(i(ω_k t + φ_k))] and F_radiation = -A_∞·ẍ - ∫ K(t - τ) ẋ(τ) dτ

(C_hs hydrostatic stiffness, A_∞ infinite-frequency added mass, K the radiation impulse response function, X the excitation coefficients). The coefficients come from a HydroChrono / BEMIO `.h5` file written from a boundary-element solution (WAMIT, NEMOH, Capytaine); a relative path is looked up in the working folder, in `OMP_HYDRO_DIR` and in the Chrono data folder. Waves: still water, regular Airy wave (height H, period T) or irregular JONSWAP / Pierson-Moskowitz sea (significant height Hs, peak period Tp, `n_omega` components with random phases from `seed`), with direction, water depth (0 = the value of the file) and a start-up ramp. Radiation: RIRF convolution (exact for the file) or a state-space approximation (faster for long runs), optionally truncated. Mass, gravity and all joints, springs, dampers and power take-off are those of the model; the body is in hydrostatic equilibrium when its weight equals the buoyancy of the file.

Channels: surge, sway, heave [m] (from the start position), roll, pitch, yaw [deg], hydro force x / y / z [N], hydro torque x / y / z [N·m], wave elevation [m] and wave velocity x / y / z [m/s] at the body. Limits: Transient study only; the step is fixed at assembly (the check warns below 20 steps per wave period); all hydrodynamic bodies of a model share one data file, sea state and radiation method; the radiation force and the wave excitation cannot be switched off separately (*Still water* removes the excitation only); linear theory (small motions about the mean wetted surface, no viscous drag or slamming). It needs a Chrono built with Chrono::FSI-TDPF and HDF5 (`-DCH_ENABLE_HDF5=ON -DCH_ENABLE_MODULE_FSI=ON -DCH_ENABLE_MODULE_FSI_TDPF=ON`, with the SEA-Stack sources); the model check names the missing option otherwise. Example: `hydro_sphere_regular_waves` (floating sphere in regular waves).

## 3D rendering

Every 3D view (model preview, results animation, CFD and 3D magnetics fields) draws one scene: the surfaces, spheres, line segments and field colors of the model or of a stored frame, in world coordinates. The **render presets** decide how that scene becomes an image. The same renderer produces the live view, the stills and videos of **Render export…**, `omp-cli render`, and the assistant tools `render_view` / `render_animation`.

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

**Render export…** (animation tab, **Export…** menu) opens a background job with progress, an estimate and **Cancel** (a cancel keeps the images written so far):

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

With several frames the frame number is added to the file name. The old **Screen capture** export stays in the menu; the dialog offers it when the renderer fails.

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

* **OpenUSD**: `omp-cli export-usd <example | model.json | results.ompr> --out scene.usda [--frames all|last|N|first:last[:step]] [--size WxH] [--camera ...] [--fps N] [--no-lights] [--run]`, or the MCP tool `export_results` with `format: "usda"`. The text file (Z up, 1 unit = 1 m) holds the scene the renderer draws: meshes with time-sampled points, normals and vertex colors (`primvars:field` in the units of the legend), spheres, points and line segments as curves, `UsdPreviewSurface` materials with `UsdUVTexture` textures (copied to `textures/`), a camera, and a dome and a distant light. It opens in Omniverse, Blender, Houdini and other USD tools, which gives you their renderers. Not exported: CFD volumes and liquid surfaces; transmission is approximated by opacity (the true values are stored as custom data). The writer is pure Rust and needs no USD library.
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

The path tracer and the geometry paths have been measured on Apple silicon (Metal) only so far (see Backends below). The checks above are verification aids; they are not a certification or qualification of the packages for any use.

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

Set-specific options are given with `--set key=value` (`omp-cli attest --help` lists them; channels are `Component|name` as printed by `omp-cli run`). `run` exits with code 2 when a result is outside its criterion; `--no-run` uses stored results. The key comes from `--key` or from the file named by `OMP_ATTEST_KEY` (`OMP_CERTIFY_KEY` is still read when it is not set); `keygen` writes `omp-attest-key.json` by default. Without `--out`, the pack folder is `<model name>.attest`, and the MCP tool writes `<stem>.attest-<tag>` next to the model. A pack holds `manifest.json` (format `omp-attest-1`, files with SHA-256 and size, tree hash, verdicts, signature), `model.omp.json`, `results.ompr`, `results/case_N.json`, `report.json`, `report.md`, `versions.txt`, `checks/<id>/...` and the `evidence/` files attached with `--evidence`. `check` recomputes every hash, rejects files that are missing, changed or not listed, recomputes the tree hash and checks the signature, and exits with code 2 on any difference; with `--public-key` a pack signed by another key fails. Packs of format `omp-certify-1` still verify. Keep the key file private.

From the assistant, the MCP tool `attest_model` writes the pack (`certify_model` is a deprecated alias), and `synthesize_from_spec` takes the argument `attest` and the spec key `verification.attest`. On the command line, `omp-cli certify` is a deprecated alias of `attest` (`certify verify` maps to `attest check`).

Every report and pack carries this statement: *Verification & validation benchmark report only; not a regulatory certification or substitute for independent physical testing and Professional Engineer (PE) sign-off.* A pack is evidence of what was run and checked with the stated criteria, not a certificate issued by a standards body, and it does not qualify a tool or a design for any use. The tables of the standards are not reproduced: where a check needs one, you supply it.

## Fatigue, life and reliability monitors

Life monitors (`ctl_life_*`) name a result channel (`Component | channel`) and, when the run has finished, evaluate its history and report damage, life and model-specific quantities as metrics and a damage history channel named after the monitor. They only post-process: nothing acts back on the simulation, and they have no interfaces.

| Kind | Input channel | Model |
|---|---|---|
| `ctl_life_fatigue` | stress, or any load scaled to Pa | ASTM E1049 rainflow, S-N curve (Basquin; Goodman / Gerber / Soderberg / Morrow / Walker mean-stress corrections, endurance limit, Marin factors) and Palmgren-Miner; spectral Dirlik, narrow band and Tovo-Benasciutti; Steinberg three-band |
| `ctl_life_solder` | temperature | rainflow with Coffin-Manson / Norris-Landzberg (SnPb, SAC; custom constants for die attach) |
| `ctl_life_bondwire` | junction temperature | rainflow with LESIT (Held et al. 1997: A = 3.025e5, α = −5.039, Ea = 9.89e-20 J) or Bayerer et al. (2008, CIPS) power-cycling life |
| `ctl_life_aging` | temperature | Arrhenius / 10 K rule aging of insulation and electrolytic capacitors |
| `ctl_life_bearing` | radial (axial) load, speed | L10 / L10m with life-modification factor a1 · a_life: a1 from the Weibull form (slope `weibull_e`, default 1.5, or `a1_user`), `a_life` a user input (default 1); choices *Basic L10* and *Modified L10m (a1 · a_life)*; no standard tables or catalog bearing data |
| `ctl_life_battery` | current (temperature, voltage) | Wang (2011) cycle fade and Schmalstieg-type calendar fade |

The same engine analyses any channel of the last run without a monitor: MCP tool `fatigue_analysis` and `omp-cli life <saved.ompr> '<json>'` take `channel`, `method` (`rainflow`, `dirlik`, `narrow_band`, `tovo_benasciutti`, `steinberg`), `scale` and `offset` (stress [Pa] = scale · channel + offset), `t_skip`, `gate`, the Basquin constants `sf` and `b`, `su`, `se`, `mean_correction`, and the spectral options (`psd_segments`, `f_min`, `f_max`, `z_allow`, `n_ref`, `steinberg_b`, `natural_frequency`). Examples: `life_cantilever_fatigue`, `life_igbt_power_cycling`, `life_gearbox_bearing_l10`.

## Phase-change materials and moist air

* **PCM** (`th_pcm`, `th_pcm_slab`, heat network): latent-heat storage by the enthalpy method. The enthalpy is h(T, φ) = c_s (T - T_sol) + (c_l - c_s) φ (T - T_sol) + L φ, zero at the solidus T_sol = T_m - ΔT/2, with the liquid fraction φ rising as a half cosine over the melting range T_m ± ΔT/2 (apparent heat capacity up to L π / (2 ΔT)). Supercooling ΔT_sc delays freezing below the melting range, and φ keeps its history (a partial melt that is cooled freezes only on the cooling branch). The energy balance m·(h_new - h_old)/Δt = ΣQ is solved by the Newton iteration of the thermal network, so latent heat is resolved at any step length and energy is conserved. The conductivity of a partly molten material is k = (1 - φ) k_s + φ k_l. A *PCM Mass* is one lumped node; a *PCM Slab* is n cells (4-400) between the faces a and b and resolves a melting front (Stefan problem) to one cell, neglecting the volume change of melting. Properties come from the attributes or from a phase-change Material of the project or the built-in library (for example `paraffin_rt42`). Channels: temperature, liquid fraction, stored energy, latent energy stored (slab: mean and side temperatures, heat flows a and b). Example: `th_pcm_thermal_battery`.
* **Psychrometrics**: moist-air properties after the ASHRAE Handbook of Fundamentals, chapter 1 (saturation pressure of water vapour over liquid water and ice after Hyland and Wexler, humidity ratio, relative humidity, enthalpy, specific volume, dew / frost point, thermodynamic wet-bulb temperature) serve the Moist-Air Coil (`th_moist_coil`: condensation, frost and defrost on a refrigerant evaporator). Moist air is an ideal-gas mixture; the enhancement factor of the saturation pressure of the mixture (about 1.0044 at atmospheric pressure) is not applied, so saturation humidity ratios are up to 0.45 % below the handbook tables (W_s(20 °C) = 0.014696 against 0.014758) while the saturation pressures agree to 1e-4. Example: `ref_ashp_frost_defrost`.
* **Compact IC models** (`th_delphi`): the JEDEC JESD51-14 two-resistor model and the DELPHI star-and-shunt network of an IC package, expanded into thermal-network nodes and conductances. Example: `th_delphi_datacenter_rack`.

## Droplets and spray (`cfd_particles`, droplet mode)

The CFD particle set has a *Droplets (one-way parcels: evaporation, erosion)* mode in which parcels are advanced on the host (`cfd/spray.rs`) with the gas velocity of the lattice at their position: Schiller-Naumann drag with the exact exponential update, gravity with buoyancy, optional d²-law evaporation and Finnie erosion of one wall face. The droplets do not act on the fluid, and the mode is not available with a followed box, the strong coupling or erosion on 2D z faces.

* **Evaporation**: Off, isothermal droplet (d²-law, d(d²)/dt = -K with K = 4 Sh ρ_g D_v ln(1 + B_M) / ρ_l, Spalding mass transfer number B_M, Ranz-Marshall Sherwood number, Sh = 2 in still gas) or lumped droplet temperature relaxing to the wet-bulb temperature; Clausius-Clapeyron vapour pressure from the boiling temperature, gas properties from the domain. A droplet of diameter d₀ in still dry air lives d₀²/K, which is the check of the example.
* **Erosion** (*Finnie (ductile metal)*): cutting wear of the parcels that hit the eroding wall, with the wall flow stress and the Finnie constants ψ and K; the parcels rebound with the restitution e or stick when e = 0. The correlation is for solid particles: for liquid droplets it gives the angle dependence and the order of magnitude only.
* *Droplets per parcel* is the number of real droplets a parcel stands for (it multiplies the evaporated mass and the erosion). Channels: airborne parcels, evaporated mass fraction, mean diameter, mean d², mean droplet temperature, mean x / y / z, mean speed, wall impacts, eroded volume, peak erosion depth.

Example: `cfd_spray_droplets_evaporation_erosion` (droplet evaporation by the d²-law and wall erosion in a still chamber).

## Periodic steady state, restart and checkpoints

* **Automatic stop at periodic steady state** (Run Setup, Transient study): *Stop at periodic steady state* with the *Cycle period T* (`periodic_period`), the *Cycle-to-cycle tolerance* (`periodic_tol`, default 1e-3; must be positive, a value of 1 or more accepts any run as periodic) and the *Minimum cycles* (`periodic_min_cycles`, default 3, never fewer than 2). At the end of every cycle T the run compares, for every result channel that is an instantaneous quantity (cumulative integrals such as heat or energy delivered, solver diagnostics and quaternions are excluded), the value at the end of the cycle and the rms over the cycle with those of the previous cycle; the run ends when the largest relative change is within the tolerance after at least the minimum number of cycles. Use it for thermal, circuit, gas and refrigerant cycles with a periodic drive. The end time must cover at least the minimum number of cycles; the model check warns otherwise.
* **Restart and checkpoint**: `omp-cli run <example | model.json> [--case N] [--restart state.omps] [--checkpoint state.omps]` (Run Setup: *Restart from* / *Save checkpoint to*; study attributes `restart_file`, `save_checkpoint_file`). A successful run writes its final state to the checkpoint file; a later run starts from it: the final temperatures of heat masses, capacitor voltages, inductor currents, battery SOC, gas volume states and shaft speeds replace the initial conditions of the matching components (matched by name). With several cases every case writes the same file, so select one with `--case N` to keep its state.

## Solid structural toolkit (`solid_*`)

Small-strain linear solid mechanics in pure Rust for analyses that the Chrono FEA bridge does not cover. The components run on their own (no interfaces, no Chrono system) on built-in, parameterized specimens, and report metrics next to the analytic reference of each specimen, channels, curves and node fields for the Fields view.

| Kind | Capability | Study | Example |
|---|---|---|---|
| `solid_elastic_2d` | plane elasticity: plate with a hole with a **submodel** (a finer O-grid around the hole takes its cut-boundary displacements from the global solution, compared with Heywood's K_t); **cyclic symmetry** (modes of a free ring from one sector, per nodal diameter, compared with thin-ring theory) | Static, Modal | `solid_plate_hole_submodel`, `solid_ring_cyclic_modes` |
| `solid_contact_2d` | segment-to-segment mortar contact (frictionless, Coulomb friction or tied; standard or dual Lagrange multipliers; Hertz cylinder, sliding blocks), frictional heating split by effusivity and thermal contact conductance | Static | `solid_hertz_contact`, `solid_sliding_frictional_heating` |
| `solid_crack_2d` | linear elastic fracture mechanics: J integral and K_I, K_II by the interaction integral on collapsed quarter-point Q8 crack tips, centre and edge cracks | Static | `solid_centre_crack_tada` |
| `solid_cohesive_2d` | delamination of DCB (mode I) and ENF (mode II) specimens with cohesive interface elements (bilinear mixed-mode law, Benzeggagh-Kenane); *Path control*: displacement control (+ viscous regularization η), **arc length (dissipation)** or arc length + viscous η | Static | `solid_enf_arc_length_snapback` |
| `solid_rve` | periodic voxel **RVE** homogenization of the elastic tensor and the thermal conductivity (fibres, spheres, layers) and short-fibre Mori-Tanaka with orientation averaging | Static | `solid_rve_fibre_composite` |
| `solid_drape` | fishnet **draping** of a woven ply over a hemisphere or half cylinder: shear angles, fibre angles per element, draped ABD matrix | Static | `solid_drape_hemisphere` |
| `solid_cure` | **cure** of a thermoset: Kamal-Sourour kinetics, DiBenedetto glass transition, CHILE modulus, chemical shrinkage; isothermal, cure cycle or adiabatic | Transient | `solid_cure_cycle` |

The *Path control* attributes of `solid_cohesive_2d` for the arc-length options: *Initial load increment ΔP* (`arc_dlambda`, force-controlled steps in the elastic range), *Initial dissipation increment Δτ* (`arc_dtau`, about G_c b h / 50), *Maximum arc-length steps* (`arc_steps`), *Target Newton iterations per step* (`arc_iter`) and *Stop at crack length* (`a_stop`). The constraint is on the energy dissipated per step (Gutiérrez 2004; Verhoosel, Remmers and Gutiérrez 2009), which follows snap-back and snap-through branches that displacement control cannot; a viscous regularization carries displacement control over local instabilities but not over a structural snap-back. Each component's reference page (component documentation) lists its equations, references and limits.

## Rigid and distributing couplings (RBE2, RBE3)

Both couple a face or connection area of an FE part (interface `nodes`) to a reference body (interface `ref`) and report the reaction forces and moments on the reference body (about its origin).

* **Distributing Coupling (RBE3)** (`fe_rbe3`): the reference body follows the mean motion of the nodes, which stay free to deform; a force F and moment M on the body are distributed as f_i = (F + (J⁻¹M) × r_i)/n. Needs translational FE nodes (corotational / ANCF solids). Use it to introduce loads, joints or bolts into a face without stiffening it. Examples: `fea_rbe3_cantilever`, `fea_bolt_pretension`.
* **Rigid Coupling (RBE2)** (`fe_rbe2`): the nodes move with the body as points of it (translations; beam and shell nodes also rotations), so the face cannot deform. *Constrained components (CM)* are the Nastran digits in the axes of the reference body: 1-3 translations x, y, z and 4-6 rotations about x, y, z; the default `123456` constrains all of them, and the rotation digits only apply to nodes that have rotations (beams and shells). Use it for stiff load introductions, bolt spiders and rigid attachments.

## Chrono::Vehicle

Wheeled vehicles (19 predefined Chrono models — HMMWV, Sedan, UAZ, Gator, CityBus, MAN 5t/7t/10t,
FEDA, Cherokee, BMW E90, ARTcar, Duro, G500, U401, MTV, LMTV, M-Role — with tire, engine,
transmission, driveline, brake and steering template options), wheeled vehicles from JSON
specification files (any chassis, suspension, steering, driveline, wheel, brake, engine,
transmission and tire template of the module), tracked vehicles (M113, Marder), terrains
(flat / box / mesh / height map rigid terrain, SCM deformable soil) and drivers (open-loop
histories, path follower on straight / circle / double-lane-change paths, data file). The
chassis is an ordinary rigid body: payloads, trailers or FE parts can be wired to it.
Predefined models are drawn with Chrono's own visualization meshes. Vehicles can also be
**assembled on the map** from subsystem template components (chassis, axles with suspension /
wheels / brakes, steering, driveline, engine, transmission, tires — any JSON template shipped with
Chrono) wired to an *Assembled Wheeled Vehicle*. The **Vehicle Performance Analysis** component
adds vehicle-frame accelerations and yaw rate and reports acceleration time, stopping distance,
peak lateral acceleration / roll / yaw rate and ride RMS acceleration. All vehicle components are
in their own library group. Vehicles take **aerodynamic drag** attributes (`cd`, `frontal_area`,
`air_density`; Chrono's `SetAerodynamicDrag`, off for Cd = 0) with an *aerodynamic drag force*
channel; further channels are the chassis roll / pitch rate, per-wheel tire camber angle and
deflection, the torque converter of automatic transmissions (slippage, input / output torque,
output speed), the maximum track shoe tension of tracked vehicles and, on SCM soil, the soil
sinkage under each wheel (channels of the terrain component).

Notes on vehicle runs. **Initial speed:** a wheeled vehicle starts rolling (chassis, suspension and
steering bodies move with `init_speed`, every wheel and axle shaft spins at speed / tire radius, so there
is no slip at the start; the nodes of deformable tires move with their wheel). Give the vehicle an initial height at which its tires touch the ground (a vehicle released above the ground lands, and the landing disturbs the speed); the engine, transmission and driveline shafts are initialized consistently with the wheel speed by Chrono. A tracked vehicle starts with its track moving consistently with the hull (shoes on the ground at rest, shoes on the upper run at twice the hull speed, sprockets and road wheels spinning, engine and driveline at the matching speeds). Other
bodies that ride on a moving vehicle (payload, sensors) must be given the same initial velocity, a
joint or bushing between a body at rest and a moving one makes the first steps jump. **Brakes:** the
vehicles have no ABS: a pedal level above about 0.5 locks the wheels of the 4000 N·m road-vehicle brakes
(slip −1) and the stop becomes 70–90 % longer than with rolling wheels. **Path follower:** the driver
lengthens the path as needed for the run (target speed, capped at 70 m/s, times the study time, plus 30 m),
so the driver never reaches the end of its path; its speed controller is a PI controller (gains 0.6 and
0.5 per m/s, integral cleared while the speed error exceeds 1 m/s). **Tracked vehicles** (M113, Marder; the Marder has only a simple driveline and needs the Simple map engine with the Automatic (simple map) transmission: with the Shafts power train its torque converter stalls it) need the
linearized implicit Euler rule (Chrono::Vehicle couples engine, transmission and driveline by
overwriting shaft speeds, which the Newton integrators never resolve; the model check selects it),
dt of at most 0.5 ms with SMC contact (the sprocket–shoe contact is stiff) and the Barzilai-Borwein solver (a direct
solver treats the lock clutches of the braked differential as rigid and the vehicle cannot steer).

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
(format 0, 1 and 2) load unchanged: they are migrated once on load (`omp/src/migrate.rs`), the load message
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
* **CFD limitations.** Moving voxelized bodies with the simplified coupling give a drag about 2 % low at 16 cells per
  diameter (re-placements are now mass- and momentum-conservative; before, −8 % and −19 % with re-voxelization every
  step; the detailed immersed-boundary coupling is about 3 % high). Staircase spheres read low: −3.7 % / −1.9 % /
  −0.6 % of the Stokes drag with 8 / 12 / 16 cells across at τ ≈ 0.93. The single-relaxation-time bounce-back walls
  depend on τ (sphere with 8 cells across: +1 % at τ = 0.7, −13 % at τ = 1.5; the run log warns above τ = 1.2): slow
  viscous flows need a small lattice velocity (now down to 0.0001; FP16 storage there changes the Stokes drag by 0.2 %).
  The two-relaxation-time operator would remove most of that τ dependence but is not more accurate near τ ≈ 0.93 for the
  examples (natural convection, fan thrust): SRT is kept (evidence in `lbm/PROTOCOL.md`). Moving bodies now cross
  periodic faces (placed as their periodic images), leave walls and far-field faces intact, and an adiabatic moving
  body keeps the heat of a closed box (the temperature DDFs got a moving-wall term; before, the temperature field of a
  body moving through fluid at a uniform temperature grew without bound). Resolved-blade rotors need ≥ 100 cells across
  the diameter and ≥ 10 across the blade chord: at 30 across the diameter the torque came out 20 times the
  blade-element value, and the model check now warns before the run with the cells, memory and run time needed (use
  the actuator disk on coarse lattices, the immersed-boundary blades for thin blades with ≥ 4–8 cells across the chord).
  Any number of moving bodies may now share one of the four object markers (the helper owns the solid cells per
  object); before, a fifth body or two bodies on one rigid body could release or count each other's cells. The
  automatic reference speed of an actuator disk (0.6·n·D, a lightly loaded rotor) can be far below the slipstream of a
  high-solidity fan: the heat-sink example's 7-blade fan reaches ≈ 9 m/s at the disk, so it sets 'Reference speed'
  to 3.6 m/s (before, the 4000 rpm case exceeded the lattice velocity limit of 0.3 at the start). Thin FE parts with the
  simplified coupling are thickened by the staircase (the flexible wing example: drag 3.4 N instead of 1.0 N with the
  detailed coupling). The natural-convection reference for the
  resolved heat transfer is Morgan's correlation: at Ra ≈ 3100 it differs from Churchill–Chu by 15 %.
* **Model-check rules added.** Circuits: node voltages undefined by current-source cut-sets or (in a DC
  operating point) by capacitors; circuit components in a modal or frequency study of a mechanical
  model; machines on shafts without inertia; the stability of the explicit motor ↔ shaft coupling
  (the Run Setup step against J·R_a/k² for a DC motor). Heat network: a heated group of nodes without
  a sink in a Static study, coolant streams that do not leave the volume they enter (mass balance).
  Gas: open pipe ends. Machines: the `housing` wiring. CFD: compute device and lattice memory. All models: unknown attribute keys (typos in hand-edited files) are reported with a suggestion.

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

## Design-Space Exploration, Optimization & Uncertainty Quantification

The `omp/src/opt/` module provides pure-Rust parametric optimization, Design of Experiments (DOE),
surrogate modeling and PINNs, forward-mode automatic differentiation, Tier-A discrete adjoints, and
Monte Carlo uncertainty quantification (`omp/src/opt/{mod.rs, schema.rs, kpi.rs, engine.rs}`).

### Parametric Optimization & DOE (`OptSetup`)

* **Design variables (`DesignVar`):** bound to `CaseParam` names (used in component attributes or
  `GeometryAsset` features as `[param]`), with domain `VarKind::Continuous { lo, hi, log_scale }`,
  `VarKind::Integer { lo, hi }`, or `VarKind::Discrete(Vec<f64>)`, plus optional `unit` (automatically
  converted to the `CaseParam` unit during evaluation, or to SI if the `CaseParam` has an empty unit)
  and `initial` value.
* **Objectives (`Objective`) & constraints (`Constraint`):** scalar expressions written in
  `MeasurementExpr` (`expr`). Objectives take `OptGoal::Minimize`, `OptGoal::Maximize`, or
  `OptGoal::Target(f64)` (`(y - target)^2`), `weight` (default `1.0`), and `unit`. Constraints take
  `CmpOp::Le` (`y <= limit + tol`), `CmpOp::Ge` (`y >= limit - tol`), or `CmpOp::Eq`
  (`|y - limit| <= tol`), where positive margin values measure violation.
* **DOE samplers (`DoeSampler`):**
  * `MaximinLhs` — maximin Latin Hypercube Sampling (default).
  * `Sobol` — scrambled Sobol quasi-Monte Carlo sequence (`SobolSeq`).
  * `Halton` — scrambled prime-base Halton sequence with Braaten–Weller permutations.
  * `Ccd` — rotatable Box–Wilson Central Composite Design (full $2^d$ factorial for $d \le 4$,
    Resolution IV/V fractional factorial for $d \ge 5$, scaled by $1 / n_c^{1/4}$ onto $[0, 1]^d$,
    plus $2d$ axial star points and center point).
* **Solver (`OptMethod`) & Surrogate (`SurrogateKind`) Selection:**
  * `Auto` dispatches to `BayesianOpt` (multi-objective with `max_evals <= 96`, $d \le 8$, all
    continuous; or single-objective with `max_evals <= 150`, $d \le 15$), `Nsga2` (other
    multi-objective runs), `LbfgsB` (`use_gradients == GradMode::On` and all continuous), `Bobyqa`
    ($d \le 6$, all continuous, unconstrained, `max_evals <= 250`), or `CmaEs` (fallback).

| Selection | Kind | Best For & Key Characteristics |
|---|---|---|
| `OptMethod::BayesianOpt` | Solver | Expensive physics runs ($d \le 15$, $\le 150$ evals); Matérn-5/2 ARD GP with $\log(\mathrm{EI})$ (Ament et al. 2023), UCB, `cei_log`, 2D/QMC `EHVI`, and async `Kriging Believer` batching. |
| `OptMethod::MultiFidelity` | Solver | DOE → surrogate screening (`verify_top_k`) → BO refinement (`run_optimization`); `optimize_fn_multifidelity` uses Kennedy & O'Hagan (2000) `CoKriging` with cost-weighted infill. |
| `OptMethod::CmaEs` | Solver | Multimodal, noisy, or $d > 10$ single-objective runs; active $(\mu/\mu_w, \lambda)$-CMA-ES (Hansen 2016) with box penalty and IPOP restarts. |
| `OptMethod::Nsga2` | Solver | 2+ competing objectives when budget $> 96$ or $d > 8$; Deb constrained domination, SBX, polynomial mutation, 2D/3D/QMC hypervolume. |
| `OptMethod::Bobyqa` | Solver | Smooth, low-dim ($d \le 6$), unconstrained local refinement via $2d+1$ quadratic trust-region interpolation. |
| `OptMethod::NelderMead` | Solver | Small-dim, noisy/non-smooth local search via bounded simplex with degenerate-simplex restart. |
| `OptMethod::LbfgsB` | Solver | Smooth continuous problems with exact/AD/adjoint gradients (`optimize_fn_grad` / `slsqp_penalty` Augmented Lagrangian) or FD. |
| `SurrogateKind::GpMatern52` | Surrogate | Default smooth global surrogate (`GaussianProcess`) with calibrated $\sigma(x)$ (`pred_std`) and LOO $Q^2$ / NRMSE. |
| `SurrogateKind::Pce` | Surrogate | Orthonormal Hermite/Legendre/Jacobi expansions with hyperbolic truncation, hat-matrix LOO $Q^2$, and exact Sudret Sobol indices. |
| `SurrogateKind::Rbf` | Surrogate | `ThinPlateSpline`, `Gaussian`, or `WendlandC2` with linear polynomial tail and exact Rippa (1999) LOO $Q^2$ / NRMSE. |
| `SurrogateKind::MlpPinn` | Surrogate | `Tanh`/`Silu` MLP with exact 2-jet spatial derivatives, reverse-over-2-jet parameter gradients, AdamW + L-BFGS-B polish, and optional `PdeResidual` / `ConservationSpec`. |
| `SurrogateKind::ExternalOnnx` | Surrogate | Reserved variant; currently falls back to `GpMatern52` in `SurrogateModel::fit_unit`. |

* **Robust Design Optimization (RDO):** when `OptSettings::rdo_sigma_weight > 0` and `Project::mc`
  has uncertain variables, each candidate is evaluated over `rdo_samples` Sobol perturbations drawn
  through the Gaussian Copula and scored by $\mu + w\,\sigma$ (`rdo_score`).
* **Defaults (`OptSettings`):** `doe_samples = 16`, `max_evals = 80`, `batch_size = 0` (auto worker
  count), `seed = 42`, `max_wall_s = 600.0`, `use_gradients = GradMode::Auto`, `rdo_sigma_weight = 0.0`,
  `rdo_samples = 16`.
* **Thread pool:** the parallel candidate evaluations of the optimizer run in their own pool of (host threads / 2) threads, clamped to 1..4, so that they leave cores to the solvers inside each evaluation; `RAYON_NUM_THREADS` lowers it further. `OMP_OPT_THREADS=N` sets the pool size explicitly (N ≥ 1, at most the host's hardware threads) and then `RAYON_NUM_THREADS` is ignored.

### `MeasurementExpr` KPI & Constraint Language (`omp/src/opt/kpi.rs`)

Objectives, constraints, and Monte Carlo KPIs are evaluated on each `CaseResult` using
`MeasurementExpr`, which extends `crate::expr` with double-quoted channel/metric names, `[unit]`
annotations, `pi`, bare parameter names, scalar math/conditional functions (`sqrt`, `abs`, `sin`,
`cos`, `tan`, `asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh`, `atan2`, `exp`, `ln`, `log10`,
`floor`, `ceil`, `round`, `sign`, `min`/`max` multi-arg, `pow`, `hypot`, `eq`, `ne`, `lt`, `gt`,
`le`, `ge`, `if`), and result-reduction functions:

| Function | Signature / Meaning |
|---|---|
| `metric` | `metric("comp", "name")`, `metric("comp.name")`, or `metric("comp / name")` — scalar run metric from `CaseResult::metrics` |
| `max`, `min` | `max(ch)`, `min(ch)` — extremum of time-series channel `ch` (with 1 string arg; 2+ numeric args compute scalar max/min) |
| `final`, `initial` | `final(ch)`, `initial(ch)` — last / first finite sample of channel `ch` |
| `mean`, `rms` | `mean(ch)`, `rms(ch)` — arithmetic mean / root-mean-square over finite samples |
| `integral` | `integral(ch)` — trapezoidal time integral $\int y(t)\,dt$ over `res.time` |
| `at_time` | `at_time(ch, t)` — linear interpolation of channel `ch` at time `t` (supports `[unit]`) |
| `peak_freq`, `peak_amp` | `peak_freq(ch)`, `peak_amp(ch)` — peak frequency [Hz] and amplitude from `res.spectra` or radix-2 FFT + golden-section DFT refinement on time-series |
| `settling_time` | `settling_time(ch, target, band_frac)` — last time [s] where $\|y - \text{target}\| > \text{band\_frac} \cdot \max(\|\text{target}\|, 10^{-9})$ |
| `overshoot` | `overshoot(ch, target)` — fractional step overshoot beyond `target` relative to $\|\text{target} - y_0\|$ |
| `mode_freq`, `mode_damping` | `mode_freq(idx)`, `mode_damping(idx)` — 1-based index into `res.modes` (frequency [Hz], damping ratio $\zeta$) |
| `spectrum_max`, `spectrum_min` | `spectrum_max(ch)`, `spectrum_min(ch)` — max / min value across `res.spectra` |
| `spectrum_at` | `spectrum_at(ch, freq)` — linear interpolation of spectrum `ch` at frequency `freq` |

Concrete examples used in the built-in models:
* Transient settling & overshoot: `settling_time("Suspension.deflection", 98.1 / k, 0.02)`, `overshoot("Suspension.deflection", 98.1 / k)`
* Electro-thermal & mechanical peaks/means: `final("ReturnSpring.force")`, `max("CoilMass.temperature (°C)")`, `(0.5 * v_dd - mean("Cload.voltage")) / v_dd`
* Frequency / AC & acoustic TL sweeps: `spectrum_at("Source.transmission loss", 300.0)`, `pow(spectrum_at("Vout.voltage magnitude", 1000.0) + 3.01, 2)`
* Scalar run metrics & unit expressions: `metric("Cylinder1.IMEP (net, last cycle)")`, `metric("Compressor.COP heating")`, `100 [mm] + 0.5 [m]`

### Monte Carlo Uncertainty Quantification (`McSetup`)

* **Marginal distributions (`Distribution`, 8 families):**
  `Normal { mean, std }`, `TruncatedNormal { mean, std, lo, hi }`, `LogNormal { mu_ln, sigma_ln }`,
  `Uniform { lo, hi }`, `Triangular { lo, mode, hi }`, `Weibull { shape, scale }`,
  `Beta { alpha, beta, lo, hi }`, and `Empirical { values, weights }`.
* **Correlation & sampling:** `CorrelationSpec` specifies sparse pairwise correlations
  `(var_a, var_b, rho)` transformed through `GaussianCopula` (Nataf mapping with `faer` Cholesky
  decomposition and eigendecomposition PSD repair via eigenvalue clipping). `McSampler` supports
  `Plain`, `Lhs`, and `Sobol` (default `Sobol`, `n_samples = 256`, `seed = 42`, `max_wall_s = 600.0`).
* **Surrogate acceleration & sensitivity analysis:**
  * Setting `use_surrogate = true` trains surrogates on `surrogate_train_samples` (default `64`)
    physics runs and evaluates `n_samples` on the surrogate (`SurrogateKind::Pce` default in MC;
    also supports `GpMatern52`, `Rbf`, and `MlpPinn`).
  * When `compute_sobol = true` (default), first-order ($S_i$) and total-effect ($S_{Ti}$) Sobol
    indices are computed analytically from PCE expansions (Sudret 2008) or via Saltelli (2010) /
    Jansen (1999) $(d + 2) n_b$ blocks (`saltelli_unit_matrices`, `saltelli_sobol_indices`) using the
    centered estimator `(yb[k] - mean) * (yab[k] - ya[k])` to prevent DC-offset variance blowup when
    $|\mu| \gg \sigma$. Every `KpiStats` also reports `pearson_r`, `spearman_rho`, and partial rank
    correlation (`prcc`).
* **Reliability & capability metrics:**
  * Failure probability $P_f$ from constraint violations (`pf`), exact Clopper–Pearson 95%
    confidence interval (`pf_ci95`), and Hasofer–Lind generalized reliability index
    $\beta = -\Phi^{-1}(P_f)$ (`reliability_beta`).
  * Per-KPI (`McOutputSpec`) summary (`mean`, `std`, `skewness`, `excess_kurtosis`, quantiles
    `p1`, `p5`, `p25`, `p50`, `p75`, `p95`, `p99`, Freedman–Diaconis / Sturges histogram) and
    process capability indices $C_p = (\mathrm{USL} - \mathrm{LSL}) / (6\sigma)$ and
    $C_{pk} = \min((\mathrm{USL} - \mu)/(3\sigma), (\mu - \mathrm{LSL})/(3\sigma))$ when `lsl` / `usl`
    are provided.
  * Streaming waveform envelopes (`PercentileBandAccumulator` → `PercentileBand`) compute pointwise
    `p5`, `p25`, `p50`, `p75`, `p95` bands over `McSettings::tracked_channels` (time series or spectra).

### Differentiable Kernels, Forward AD & Pure-Rust Surrogates / PINNs

* **Forward-mode AD (`omp/src/opt/ad.rs`):** stack-allocated real `Dual64<N>` and complex
  `DualC64<N>` dual numbers with exact elementary, transcendental, and `atan2`/`hypot`/`pow_dual`
  derivatives, plus the `GradProvider` trait consumed by `optimize_fn_grad` and `optimize_grad_provider`.
* **Tier-A discrete adjoints (single LU / complex-LU factorization reuse):**
  * **WBM Acoustics (`wbm/src/solver.rs`):** `solve_with_adjoint` / `AdjointSolver` (`solve_adjoint`
    for $A^T \lambda = g$ with equilibrated LU factors, `spl_grad_w` Wirtinger $\partial\mathrm{SPL}/\partial w$,
    `face_bc_sensitivity` / `source_sensitivity` for $dJ/dx = \partial J/\partial x + 2\,\mathrm{Re}(\lambda^T(db - dA\,w))$,
    and zero-solve single-face boundary sensitivities).
  * **Thermal Network (`omp/src/thermal_net.rs`):** `steady_adjoint` / `steady_param_grads` (exact
    steady-state $dJ/dp$ via $J_T^T \lambda = \partial J/\partial T$) and `transient_param_grads`
    (exact discrete-in-time backward Euler adjoint over $n$ steps).
  * **Circuits DC & AC (`omp/src/circuit/engine.rs`):** `dc_adjoint` / `dc_param_grads` (at converged
    nonlinear MNA operating points including `Diode` and `Pv`) and `ac_solve_with_adjoint`
    ($Y^T \lambda = (\partial J/\partial v)^T$ with Wirtinger parameter sensitivities).
  * **Gas Acoustic Networks (`omp/src/gas/acoustic.rs`):** `solve_freq_adjoint` solving
    $Y p = q$ and $Y^T \lambda = (\partial J/\partial p)^T$ to return `AcousticGrads` (`duct_len`,
    `duct_area`, `volume`, `neck_r`, `neck_l`, `neck_area`, `source_q`).
* **Pure-Rust surrogates & PINNs (`omp/src/opt/{gp.rs, pce.rs, surrogate.rs, pinn.rs}`):**
  `GaussianProcess` (`GpMatern52`), `Pce`, `RbfSurrogate`, `CoKriging`, and `MlpPinn` (unified by
  `SurrogateModel` and `screen_surrogate`, with `SurrogateDiagnostics` warning when LOO $Q^2 < 0.95$).

### GUI Workflow, CLI & `.ompr` Persistence

1. **Variable promotion:** click `[ ]` (left-click for `Make Case Parameter`; right-click or `▾`
   menu for `Promote to Optimization Variable (DesignVar)` or `Promote to Uncertain Variable (UncertainVar)`)
   on numeric or vector attributes in the property panel.
2. **Setup:** open **Cases** → **Optimization** or **Monte Carlo** sub-tabs to edit variables,
   marginal distributions, correlations, `MeasurementExpr` objectives/constraints/KPIs, solver or
   sampler settings, and click **Run DOE**, **Run Optimization**, or **Run Monte Carlo**.
3. **Design-Space Explorer (`RTab::DesignSpace`):** inspect results in **Results → Design Space**
   across seven sub-tabs (`DsTab`): **Convergence**, **Pareto Front**, **Parallel Coords** (with
   axis brushing), **Pair Matrix**, **Sensitivity** (Sobol $S_i$ / $S_{Ti}$, Pearson $r$, Spearman
   $\rho$, PRCC), **Response Surface** (1D/2D GP mean & uncertainty slices), and **Monte Carlo**
   (histograms, empirical CDFs with LSL/USL markers, $C_p/C_{pk}$, $P_f$, $\beta$, and tracked
   `P5`/`P25`/`P50`/`P75`/`P95` waveform bands).
4. **Candidate Action Bar:** select any candidate to inspect its parameters, objectives and feasibility,
   then click **Apply design to model** (writes parameters into Case Setup, undoable), **Add as Case**,
   or **Inspect full 3D/CFD results** (re-runs that single candidate in `EvalMode::Full`).
5. **Archive persistence & CLI:** `.ompr` files (`save_file_full` / `load_file_full`) store
   `OptimizationResult` and `MonteCarloResult` alongside the project and case results. Headless runs:
   ```bash
   cargo run --release -p omp --bin omp-cli -- doe model.json --out doe.ompr --json
   cargo run --release -p omp --bin omp-cli -- opt opt_spring_mass_tuning --out opt.ompr
   cargo run --release -p omp --bin omp-cli -- mc  mc_tolerance_stackup_circuit_thermal --out mc.ompr
   cargo run --release -p omp --bin omp-cli -- show opt.ompr
   ```
6. **Built-in optimization, UQ, and PINN examples (`omp/src/demos/`):**

| Example ID | Domain | Solver / Surrogate | Objective(s) & Constraints |
|---|---|---|---|
| `opt_spring_mass_tuning` | 3D Mechanics | `BayesianOpt` (`GpMatern52`) | Minimize settling time & $f_n = 2.5$ Hz error; overshoot $\le 5\%$. |
| `opt_solenoid_force_mass` | 0D+3D Electro-thermal | `BayesianOpt` (`GpMatern52`) | Maximize net force & minimize mass; $T_{\text{coil}} \le 100\,^\circ\text{C}$, $P \le 80$ W. |
| `opt_cmos_inverter_delay_power` | 0D Electro-thermal | `Nsga2` | Pareto delay deficit vs average power; $T_j \le 95\,^\circ\text{C}$. |
| `opt_gas_spark_timing` | 0D+1D SI Engine | `BayesianOpt` (`GpMatern52`) | Maximize IMEP; knock integral $\le 0.9$, $p_{\max} \le 80$ bar. |
| `opt_nozzle_contour_shape` | 1D Propulsion | `BayesianOpt` (`GpMatern52`) | Maximize sea-level $I_{\text{sp}}$; $p_c \le 10$ MPa, $p_e \ge 0.4\,p_b$. |
| `opt_co2_heat_pump_cop` | 0D Refrigeration | `BayesianOpt` (`GpMatern52`) | Maximize CO₂ heating COP; water outlet $\ge 65\,^\circ\text{C}$. |
| `opt_cfd_propeller_surrogate` | 0D+3D CFD Rotor | `BayesianOpt` (`GpMatern52`) | Maximize thrust & FM; FW-H tonal OASPL $\le 65$ dB. |
| `mc_tolerance_stackup_circuit_thermal` | 0D Electro-thermal UQ | `Sobol` MC + `Pce` (256 samples) | Correlated tolerances, $P_f(T > 105\,^\circ\text{C})$, $C_{pk}$, Sobol indices. |
| `pinn_heatsink_thermal_opt` | 0D Electro-thermal | `MultiFidelity` + `MlpPinn` | Pareto heat-sink area vs resistor temperature; $T_r \le 85\,^\circ\text{C}$. |
| `pinn_muffler_acoustic_opt` | 1D Exhaust Acoustics | `MultiFidelity` + `MlpPinn` | Maximize 300 Hz transmission loss; chamber volume $\le 4.5$ L. |
| `pinn_rlc_filter_opt` | 0D AC Circuit | `MultiFidelity` + `MlpPinn` | 1 kHz Butterworth response; 10 kHz $\le -35$ dB, peaking $\le 0.5$ dB. |
| `pinn_suspension_mc_uq` | 3D Quarter-Car UQ | `Sobol` MC + `MlpPinn` (512 samples) | Correlated ride UQ, $P(a_z > 12\ \text{m/s}^2)$, Sobol indices, P5–P95 bands. |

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
  the other binaries (`cargo build --release -p omp --bin omp-mcp`, or `--bins` for all of them) and shipped next to `omp` in the packages.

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
| `run_study`, `get_results` | run the active cases (cancellable); compact results: channel final / min / max (taken in turns from every component), modes, spectrum peaks, metrics, the model-check warnings, errors and log tail; time series on request |
| `list_examples`, `load_example`, `new_model`, `open_model`, `save_model` | example models and model files |
| `render_view`, `render_animation` | figures of the model or of its stored results: one image, or numbered frames along a fixed, orbit or follow camera with an optional GIF / MP4; presets, environment, volume and color mode as in [3D rendering](#3d-rendering) |
| `export_results` | CSV, VTU, VTKHDF, Touchstone, SPICE, glTF binary (`glb`), offline WebGL2 viewer (`html3d`) and animated OpenUSD (`usda`) files |
| `list_subassemblies`, `create_subassembly`, `add_subassembly_instance`, `enter_subassembly`, `exit_subassembly`, `expose_port`, `expose_param`, `unexpose`, `explode_subassembly`, `save_subassembly`, `load_subassembly`, `delete_subassembly` | subassemblies: group components into a block with ports and exposed parameters, add instances, open a level, ungroup, save to / load from the user library |
| `define_optimization`, `define_monte_carlo` | configure or update `OptSetup` (`vars`, `objectives`, `constraints`, `settings`, optional auto-creation of missing `CaseParam`s) or `McSetup` (`vars` with 8 marginal distribution families, `correlations`, `outputs` with optional `lsl`/`usl`, `constraints`, `settings`); validates `MeasurementExpr`s and correlation matrices |
| `run_doe`, `run_optimization`, `run_monte_carlo` | run DOE (`maximin_lhs`, `sobol`, `halton`, `ccd`), parametric optimization (`auto`, `bayesian_opt`, `cma_es`, `nsga2`, `bobyqa`, `nelder_mead`, `lbfgsb`, `multi_fidelity`), or Monte Carlo UQ (`plain`, `lhs`, `sobol`) with compact JSON summaries (`best_candidate`, `pareto_front`, `pf`, `reliability_beta`, `top_sensitivities`) |
| `train_surrogate`, `screen_surrogate` | fit `gp_matern52`, `pce`, `rbf`, or `mlp_pinn` surrogates on verified candidates (reporting LOO $Q^2$ and NRMSE); read-only `screen_surrogate` screens up to 50,000 QMC samples + L-BFGS-B/NSGA-II polish and returns candidates with `verified: false` and `pred_std` |
| `get_design_space_summary`, `promote_and_verify`, `apply_design` | paginate/filter candidates, Pareto front, surrogate diagnostics, MC summary, and the Engineering Design Log; verify candidate IDs or surrogate parameter vectors against the true physics solver (`eval_mode`: `full` or `kpi_only`, setting `verified: true`); write a verified design into `project.cases` (`update_case` or `add_case`, converting `DesignVar` units) |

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
| CFD: cylinder at Re = 100, spring-mounted cylinder, natural convection, actuator-disk rotor (skipped without `omp-lbm` and a compute device) | Strouhal number and C_d, added-mass frequency, Nusselt number, induced velocity | St ≈ 0.165 and C_d ≈ 1.35, f_n·√(m/(m + m_a)), Churchill–Chu, momentum theory v_i = √(T/2ρA) |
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
| `cfd_cylinder_strouhal` | cylinder at Re = 100 | St ≈ 0.165, C_d ≈ 1.35 | St 0.14–0.19; mean C_d 1.15–1.65 |
| `cfd_free_decay_added_mass` | spring-mounted cylinder in still air | f_n·√(m/(m + m_a)) ≈ 2.38 Hz | frequency 5 %; initial amplitude < 4 mm; amplitude falls below 0.8× |
| `cfd_natural_convection` | heated cylinder, Ra ≈ 3100 | Churchill–Chu (resolved within 30 %) | correlation h within 10 % of Churchill–Chu; resolved h within 10 % of Morgan; plume rises > 0.02 m/s |
| `cfd_actuator_disk_momentum` | hovering propeller | v_i = √(T/(2ρA)) | inflow within 15 % of momentum theory; thrust 2–4.5 N; figure of merit 0.4–0.95 |
| `cfd_buoyancy_still_water` | bodies in still water | buoyancy ρ·g·V; a = g/3 | buoyancy 0.2 %; flow force < 2 % of buoyancy; pressure difference 1 %; sinking velocity 5 % and not faster than g·t/3 (measured −3.9 %, −3.1 % with a following domain, 20 cells across the radius; the viscous history force accounts for ≈ −4.1 %) |
| `cfd_conduction_shape_factor` | conduction from a cylinder in a box | Q' = 2π·k·ΔT/ln(1.08·W/D) | 5 % (steady to 1 %) |
| `cfd_sphere_stokes_drag` | creeping flow past a fixed sphere (Re = 0.03, 12 cells across, 8 D far-field box) | F = 3πμDU·(1 + 3Re/16)·K (Oseen, Haberman–Sayre wall factor of the equal-volume sphere) | 3 % (measured −1.9 %) |
| `cfd_motor_drives_rotor` | DC motor spinning an actuator-disk propeller | k·i = Q(ω); V·i = Q·ω + R·i² | 3 % |
| `cfd_moving_vs_fixed_cylinder` | Galilean invariance at Re = 40 | same mean drag | fixed C_d 1.4–1.9; moving within 3 % (measured −1.6 %); followed within 2 % |
| `cfd_viv_lock_in` | vortex-induced vibration of the spring-mounted cylinder example (Re = 100, m* = 10, ζ = 0.01, U* = 6) | lock-in f/f_n ≈ 1, A/D about 0.5–0.6 at the peak (2D laminar computations: Prasanth & Mittal 2008, Placzek, Sigrist & Hamdouni 2009) | A/D 0.40–0.62 (measured 0.464); f/f_n 5 % (measured 0.998); mean C_d > 1.8 (measured 2.2) |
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
| `demo_registry_files_are_registered` | example source files | every file in `src/demos` is registered | structural |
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

## Schematic result views: Circuit, Motor, Mechanics and Thermal

Three more Results tabs draw physics-specific views on the model-map layout (same playback, pan /
zoom, hover and click handling as the Flow view; the data is recorded during the run in
`CaseResult::circ` and `CaseResult::mech`, `circuit/viz.rs`, `mechviz.rs`, views in `app/`).

* **⚡ Circuit** (`app/circuit_view.rs`): the schematic with symbols for resistors (zigzag with a
  dissipation tint), capacitors (plates tinted by their charge), inductors, voltage / current /
  PWM sources, diodes, ideal switches, MOSFETs and IGBTs with their on / off state (channel and
  body diode lit), controlled sources, transformers, converter legs (high / low-side state and
  duty bars), machines and the FOC / V/Hz / DC controllers with their live references. Wires and
  nodes are colored by the voltage against ground (diverging colormap, legend), dots move along
  the wires with the current (speed ∝ √|i|, direction from the sign; the wire currents follow
  from Kirchhoff's law over a spanning tree of the nets). Hover for V / I / P and every channel of
  a component; click one for its V, I and P traces with mean and RMS. In a Steady State (AC) study
  the frame slider sweeps the frequency: wire / node values oscillate at a slow animation rate,
  and the bottom panel shows the selected component's V and I phasors (own scales, cos φ,
  apparent power) and |V|, |I| over the frequency.
* **🌀 Motor** (`app/motor_view.rs`): for the selected PMSM, induction or DC machine: the
  cross-section with stator slots (conductor currents as dots / crosses per phase colour) and the
  rotor at the simulated angle (magnet poles with the d-axis, cage bars, field poles and
  commutated armature), the stator current and flux vectors turning in the stator frame, the dq
  (αβ for the induction machine, with the rotor flux; voltage balance bars for the DC machine)
  vector diagram with the FOC references and the current-limit circle, the torque–speed plane
  with the operating trajectory, load torque, the torque limit of the drive (current and voltage
  limits of a PMSM, current limit and supply line of a DC drive) or the steady-state torque
  characteristic of the induction machine at the present V/Hz point, and below the phase current,
  speed, torque traces, the inverter duty ratios and the power balance (electrical, mechanical,
  copper loss).
* **⚙ Mechanics** (`app/mech_view.rs`): the mechanical schematic: shafts turn with their angle,
  springs stretch and compress next to their dashpot, spiral springs wind up, gears spin with the
  shafts they connect, clutches close with their engagement, sources and loads show torque / force
  arrows, joints a ring that glows with the reaction. The connections carry the power flow (line
  width ∝ √|P|, arrow and moving dots in the direction of the energy transfer; the power follows
  from the absorbed power of each part — inertias, springs, dampers, clutches, sources — with the
  remainder attributed to the rigid bodies). The energy panel plots kinetic, potential, elastic,
  dissipated energy and the work of the sources with the shown frame marked, next to the power
  of the selected part.
* **♨ Thermal** (`app/thermal_view.rs`, data in `src/thermviz.rs`): the heat network and its coolant
  loops on the model map. Thermal masses, connection lines and pipes are colored by temperature
  (one scale for the whole run); Coolant Flow components are pipes (a pump shows a spinning
  impeller) with dots moving along them at a speed that follows the flow rate; conduction,
  convection and radiation paths carry orange arrows (width ∝ √|Q|), heat sources and electrical
  components with a heat interface glow with their dissipation; open convection / radiation pins show
  the air / environment temperature. Below: the temperature profile around the coolant ring (shown
  frame, start of the run and peak over the run) and the key quantities of the selected part
  (flow rate, inlet / outlet temperature, enthalpy flow, heat flow, power, resistance). The tab
  opens by default for models with a coolant ring.

The **🚗 Vehicle** tab (`app/vehicle_view.rs`, data in `CaseResult::vehicles`) shows a vehicle by
subsystem. The plan view (front up) draws the chassis with its velocity vector (sideslip), the
wheels turned by their steer angle and filled by their vertical load, the horizontal tire forces
as arrows, a suspension travel gauge and a drive / brake torque bar per wheel (tracked vehicles:
both tracks tinted by their sprocket torque), a dashboard (speed, gear, engine speed / torque /
power, accelerations, sideslip, throttle / brake bars, steering dial) and an inset with the path
driven so far. The tree groups the quantities by subsystem — chassis, driver, engine,
transmission, driveline, tracks, steering, suspension, brakes — and by wheel (tire forces and
moments, slip, slip angle, steer angle, wheel travel, spring and shock force, brake and drive
torque); checked quantities are plotted below with the shown frame marked. Hover a wheel for its
values, click it to select it. The derived channels (longitudinal / lateral acceleration, yaw
rate, sideslip angle, distance travelled, engine power) are added to every vehicle after the run.

Every graph of the Flow, Circuit, Motor, Mechanics and Thermal views shows the values of its curves
at the pointer (vertical cursor, markers and a value box); hovering the schematics lists the
values of a part or connection, and hovering the x–t diagram of the Flow view gives the quantity at
that position and time.

`OMP_RESULTS_TAB=<plots|animation|flow|circuit|motor|mechanics|thermal|spectra|…>` opens a tab at start
for scripted screenshots (together with `OMP_OPEN`, `OMP_VIEW=results`, `OMP_FRAME`,
`OMP_SCREENSHOT`). A pure circuit transient without 3D parts opens on Circuit, a drive with a
machine on Motor.

## License

OpenMultiPhysics is licensed under the [MIT License](../LICENSE-MIT) or the [Apache License 2.0](../LICENSE-APACHE), at your option. The libraries it uses keep their own licenses
([third-party notices](../THIRD_PARTY_NOTICES.md), texts in [licenses/](../licenses)). In the application: **? → Licenses and
acknowledgements**; on the command line: `omp-cli licenses`.

