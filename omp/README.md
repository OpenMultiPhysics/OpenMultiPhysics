# OpenMultiPhysics (`omp`)

A system builder and post-processor for multibody / multiphysics models, written in Rust,
with **all physics done by [Project Chrono](https://projectchrono.org)** (Chrono::Core,
Chrono::FEA, Chrono::Modal, Chrono::Multicore, Chrono::Vehicle and Chrono::Peridynamics, bundled
in `../chrono`) and steady-state acoustics by the wave based method (the WBM crate in `../wbm`).

You place 0D, 1D, 2D and 3D components on a 2D **model map**, wire their ports together, set
their attributes, and run a transient, static, modal or steady-state frequency-domain study.
Electrical circuits, power converters, motor drives, lumped thermal networks and gas dynamics /
combustion networks (engines, exhaust systems, gas turbines, detonation engines, with chemistry
from [Cantera](https://cantera.org)) are components of the same map and are co-simulated with the
mechanics. A built-in AI assistant and an MCP
server (`omp-mcp`) can build and run models for you. Results open in a separate **results view** with plots (time or FFT), frequency-response and
acoustic spectra, 3D animation, mode shapes and operating deflection shapes, and summary tables.

```
Rust GUI (egui)  ──►  model map / live 3D preview / model check / case & run setup
      │
      ▼
validate.rs: connection and model rules     fe/: geometry, meshing, connection areas
      │
      ▼
assemble.rs: resolves the port network into Chrono objects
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
circuit/ (MNA circuit engine, drives, semiconductors) · thermal_net.rs (heat network)
gas/ (gas dynamics network, engines, combustion; bridge/omp_cantera.cpp ──► Cantera)
mcp/ (tool layer for the assistant and omp-mcp)
```

## Building

```bash
scripts/build_chrono.sh          # once: Chrono core + modal + vehicle (+ vehicle models) into build/chrono
cargo run --release -p omp       # GUI
cargo run --release -p omp --bin omp-cli -- list
cargo run --release -p omp --bin omp-cli -- run slider_crank     # run an example headless (number or id)
cargo run --release -p omp --bin omp-cli -- check model.json     # model check only
cargo run --release -p omp --bin omp-cli -- run slider_crank --save out.ompr   # run and save model + results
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
`data/linux/install-desktop.sh` adds the menu entry), `lib/` and `data/`, plus these READMEs and the WBM models.
`lib/` has one folder per library: `omp` (the C bridges), `chrono`, `cantera` (with fmt, yaml-cpp, SUNDIALS, HDF5,
BLAS), `mkl` (oneMKL, Linux / Windows), `occt` (OpenCASCADE) and `runtime` (C++ / OpenMP runtimes, the rest).
Linux and macOS find them through relative rpaths; Windows has none, so the executables delay-load their DLLs and
`omp::platform::init()` puts every `lib/<folder>` on `PATH` first (the executables use the static C runtime, so the
package root has no DLL). `data/` holds the Chrono vehicle data and `data/cantera` (mechanisms). The packaged CLI is
smoke-tested with only the bundled libraries (`omp-cli list`, `omp-cli info --require-cantera`; `info` prints the
Chrono and Cantera versions). `scripts/package.sh` assembles the package locally after `scripts/fetch_chrono.sh` (or
`scripts/build_chrono.sh`) and `cargo build --release -p omp --bins`. The data folders are found next to the
executable (`OMP_CHRONO_DATA` / `OMP_CANTERA_DATA` override them). The application icon is generated by
`scripts/make_icon.py` into `omp/assets/` (`icon.png` is the window icon, `omp.ico` is embedded into `omp.exe`,
macOS builds the `.icns` at package time).

## Workflow

| View | Purpose |
|---|---|
| **3D views** | Models, previews, thumbnails and results are rendered by a z-buffered software rasterizer (exact occlusion, smooth shading), with labels, arrows and legends drawn on top. Floors and vehicle terrains are drawn (SCM soil with its ruts: tiles around the vehicle are sampled every frame and kept, so the animation shows the whole deformed patch up to the shown frame); the "ground" checkbox hides them. |
| **Model Map** | Component library (left; dimension → category tree, plus a separate **Vehicle** group), canvas and attribute editor (right). **Drag a library item onto the map** (or click it, then click the map). **Connecting:** drag from a port (generous pick radius) or from the border of a box and release anywhere on another box — the line attaches where you drew it, on any side of either box; drop on a port to choose that port. In **🔗 Edit connections** mode, click a component and then another one (or drag between them): the line attaches to the facing sides of the two boxes (shortest line, kept facing when the boxes move). The ports are chosen automatically when the pair is clear (e.g. the next free end of a joint), otherwise a popup asks for them. Click a line to edit it in the attribute panel: the port on each component (only compatible ports are offered), the sides it attaches to, bend points. **Tidy lines** attaches every line to facing sides. Drag a port onto a side of its own box to move it; drag a box's bottom-right corner to resize it; right-click → Set image… to show your own PNG / JPEG in the box. Drag a line to add a bend point, double-click a bend point to remove it. Right-click for duplicate / delete / straighten / reset ports / notes. **⌘/Ctrl+Z** undo, **⌘/Ctrl+Shift+Z** or **⌘/Ctrl+Y** redo. The **🧊 3D preview** button opens the assembled model in 3D. |
| **Model check** | Validation rules run while you edit: issues are badges on the map and listed in the bottom panel; a connection that would create an error is refused with the reason. Runs are blocked while errors remain. |
| **Example Library** | 172 examples, chosen in two tiers — physics group (Acoustics, Chemistry, Electrical, Fluids & combustion, Mechanics, Thermal; derived from the components, so a model belongs to every physics it simulates) then problem type — with 3D thumbnails (model-map sketches for 0D models): ports of Project Chrono demos, the *Nami scooter* application (port of `keonjoe/Nami-Simulator`: scooter over a bump, load and stress of the steering column; case parameters `rider_kg`, `speed_kph`, `bump_type`, `bump_h`, `bump_len`), 23 *Electrical circuits* / *Electrical drives* examples, 3 *Heat transfer* examples, 17 *Gas dynamics* / *Combustion* / *Exhaust acoustics* / *Engines* / *Propulsion* examples (ECU-controlled I4 and V8, spark timing sweep), 7 *Chemistry (Cantera)* examples and 36 *Acoustics (WBM)* examples, searchable and grouped by topic. |
| **AI Assistant** | The **🤖 Assistant** toolbar button opens a chat window with a language model of your choice that edits, runs and explains the open model; its **ⓘ Info** tab shows how to connect external MCP clients. See [AI assistant and MCP](#ai-assistant-and-mcp). |
| **Help** | Every attribute and Run Setup field has an ⓘ info icon (meaning, formula, Chrono class / method). **📖 Component documentation** in the attribute editor opens the reference page of the component; Help → Documentation opens the manual with the full component reference. |
| **Case Setup** | Parametric cases. Click `[ ]` next to any numeric attribute to turn it into a case parameter `[name]`; each column is a case. Active cases run in parallel. A parameter field also accepts an expression of the parameters (`-speed_kph/3.6`, `if(eq(shape, 1), 0.2, -5)`: `+ - * / ^`, `pi`, `sqrt abs sin cos tan atan atan2 exp ln min max pow eq lt gt if`), and a vector attribute three of them separated by `;`. |
| **Run Setup** | Three sections. **Study settings**: study type (transient / static / modal / steady state (frequency domain)) with its time range and step, number of modes, damped modes, frequency sweep (range, number of points, linear or logarithmic, structural loss factor), static pre-load. Numbers can be typed in scientific notation (`1e-6`, `2.5×10^3`); the time step and output interval must be at least 1e-8 s. **Integrator & solver settings**: Chrono integrator (Euler implicit linearized, Euler implicit, HHT, Newmark), solver (SparseQR, SparseLU, Pardiso MKL / Apple Accelerate, MUMPS, ADMM, Barzilai-Borwein, APGD, PSOR), Chrono::Multicore (Auto / On / Off, with the system the model will run on) and OpenMP threads. **Global physics settings**: gravity, contact method and SMC contact model, collision envelope and margin. |
| **Results** | Channel tree per component; plots grouped by unit (time histories or FFT), cases overlaid; 3D animation colored by a quantity chosen in the tree that lists only what the result contains — displacement, von Mises stress, temperature, or the named scalar field (e.g. *electric potential [V]*) — (selectable colormap, smooth shading, follow camera for vehicles) with **force and moment vectors** at every joint and contact (auto-scaled, scale factor, full vector or x / y / z component); mode table and mode-shape animation; acoustic spectra; **3D field viewer** (Fields tab); **flow view** of gas networks (Flow tab); **audio clips** of acoustic results (Audio tab); the left tree follows the open tab (channels for plots, spectra for the Spectra tab, field / quantity / frequency / slices for Fields, mode table, color quantity / component / frequency, colormap, range, deformation, display toggles and vectors for the animation; the 3D views themselves keep only play / pause, timeline / frequency / phase scrubbing and camera controls); summary with metrics; log; CSV export. |
| **Files** | Models are JSON (`.omp.json`); **File → Save with results** writes the model and its results to one compressed `.ompr` file, which File → Open restores (model and results). Unsaved changes are confirmed before New / Open / example / quit. |

### Library organisation

Each dimension (0D, 1D, 2D, 3D) is split into **Rigid bodies**, **Flexible bodies**,
**Connections**, **Boundary conditions**, **Additional analysis**, **Vehicle systems**,
**Electrical circuits, power electronics, drives**, **Heat transfer (lumped thermal network)** and
**Gas dynamics, combustion & engines (Cantera)**.
Components that apply to several dimensions (supports, loads, joints) are listed in each.
The **physics filter** above the tree (All · Acoustics · Electric · Fluids & combustion · Mechanics · Thermal, in
alphabetical order; several can be combined) narrows the tree to the components of those physics types; FE Solid Parts count
for mechanics, thermal and electric (their physics attribute), electro-mechanical machines for
electric and mechanics.

### Boundary conditions come from components

Objects never carry supports or loads in their own attributes. Supports, imposed motions,
forces and moments, pressures, temperatures, heat fluxes, convection, radiation, heat sources
and electric potentials are boundary-condition components wired to the body, beam end, edge,
face or connection area they act on. Every time history (functions of time) can be imported
from a CSV / TXT / DAT file (column choice, scale, reload).

### Connection rules
* Ports are **owners** (square: a body frame, shaft, beam end, plate edge or surface, FE
  connection area, vehicle chassis) or **connectors** (circle: joints, springs, gears, motors,
  boundary conditions, probes).
* Ports wired together form a node. Connectors act on the node's owner. Several owners in one
  node are welded together: a fixed joint between bodies, node-to-body attachments, node welds,
  a unit-ratio gear for shafts; several node sets without a body are tied by a rigid spider
  frame at their centroid.
* Joints wired to node sets (faces, areas) act through an automatic rigid spider frame.
* An unconnected joint port is attached to ground; an unconnected boundary condition is an error.
* Domains: **3D mechanical** (blue), **1D shaft** (orange) and **vehicle system** (green).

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

## Finite element parts

**FE Line / Shell / Solid Parts** expose every element type of Chrono::FEA:

| Part | Elements |
|---|---|
| Line | `ChElementBeamEuler`, `ChElementBeamIGA` (B-spline order), `ChElementBeamTaperedTimoshenko`, `ChElementBeamTaperedTimoshenkoFPM`, `ChElementBeamANCF_3243`, `ChElementBeamANCF_3333`, `ChElementCableANCF`, `ChElementBar`, `ChElementSpring` |
| Shell | `ChElementShellReissner4`, `ChElementShellANCF_3423`, `ChElementShellANCF_3443`, `ChElementShellANCF_3833`, `ChElementShellBST`; isotropic or orthotropic Reissner / Kirchhoff / ANCF materials |
| Solid | `ChElementTetraCorot_4`, `ChElementTetraCorot_10`, `ChElementHexaCorot_8`, `ChElementHexaCorot_20`, `ChElementHexaANCF_3813`, `ChElementHexaANCF_3813_9`, `ChElementHexaANCF_3843`, `ChElementTetraCorot_4_P` (scalar heat conduction / electrostatics); multiphysics thermal, thermo-elastic and Neo-Hookean (`ChFEModel*` with `ChFieldElementTetrahedron4` / `Hexahedron8`) |

* **Geometry**: primitives (box, sphere, cylinder, cone, torus, ellipsoid; rectangle, circle,
  ellipse, polygon in a placed plane; line, arc, polyline, helix) combined with union /
  subtract / intersect, imported closed STL / OBJ surfaces (CAD exports, usable in booleans),
  imported shell surfaces, point files, ready volume meshes (Gmsh `.msh` v2/v4, Abaqus
  `.inp`, TetGen `.node/.ele`), and CAD files (STEP / IGES / BREP, triangulated by
  OpenCASCADE when available; also usable as rigid-body geometry).
* **Meshing**: element type and order (quadratic elements get mid-edge nodes projected onto the
  geometry), element size, minimum size and growth rate. Tetrahedra and triangles come from a
  Kuhn lattice refined by Rivara longest-edge bisection towards the boundary, with boundary
  nodes snapped onto the surface (never inverting an element); single boxes / rectangles get
  exact structured meshes; hexahedra are uniform voxels with snapped boundary nodes.
* **Boundary quality**: tetrahedral meshes are checked for a **jagged boundary** — surface nodes
  left off the true surface (spikes where a vertex could not be snapped, steps where elements
  were dropped) when the elements are too large for holes, fillets or thin walls. The mesher
  removes such spikes, pulls stepped nodes onto the surface, and refines towards the boundary
  automatically (minimum size halved, up to three times) until the boundary follows the
  geometry. What cannot be resolved is reported in the FE part editor, the run log and the model
  check, with a suggested element size (hexahedra are uniform: reduce the size or use tetrahedra).
* **Connection areas**: painted in the FE part window (brush on the mesh), node lists, inside a
  box / sphere, on a plane, nearest node to a point, or all nodes. Each area is a port.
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
* **Model reduction**: optional Craig-Bampton / Herting reduction with Chrono::Modal
  (`ChModalAssembly`), keeping the connection-area nodes as boundary nodes.

## Peridynamics

The **Peridynamic Solid / Liquid** component (Chrono::Peridynamics) fills a box or sphere with
particles bonded within a horizon: bond-based (`ChMatterPeriBB`, implicit `ChMatterPeriBBimplicit`),
state-based linear elastic (`ChMatterPeriLinearElastic`), spring (`ChMatterPeriSprings`, breakable)
and liquid (`ChMatterPeriLiquid`) matter. Bonds break beyond a critical stretch (fracture; channels
for bond counts, broken-bond fraction and particle speeds); surface particles collide with bodies,
floors and FE parts. A Fixed Support wired to its region port clamps the particles in a box.

## More Chrono classes

Besides the joints, springs, motors and power-train elements listed in the library, the
lock-formulation links `ChLinkLockBrake` (joint brake), `ChLinkLockClearance` (revolute joint with
clearance), `ChLinkLockLinActuator`, `ChLinkLockPointSpline` and `ChLinkLockTrajectory`, the
driveline motors `ChLinkMotorRotationDriveline` / `ChLinkMotorLinearDriveline` (coupled to 1D
shafts), `ChParticleCloud`, `ChLoadBodyInertia`, `ChLoadHydrodynamics` (added mass) and the plastic /
mate bushings are components. `ChFeeder` is not offered: it only works with NSC contact, while
OpenMultiPhysics uses SMC (use a Conveyor).

## Electrical circuits, power electronics and drives

Components of kind `el_*` (library folder *Electrical circuits, power electronics, drives*) are
simulated by a pure-Rust circuit engine (`omp/src/circuit/`), co-simulated with Chrono:

* **Engine** (`engine.rs`): modified nodal analysis (node voltages plus branch currents of voltage
  sources, inductor windings, controlled sources, transformers and meters), time integration with
  one set of companion coefficients for every dynamic element (capacitors, inductors, transformers,
  machine windings): TR-BDF2 (default, second order, L-stable), trapezoidal, variable-step BDF2
  (Gear-2) or backward Euler. After a switching event or a source discontinuity the state
  derivatives are re-initialized for the new topology and the step is a TR-BDF2 step, so the
  restart is second order too (a backward-Euler restart dissipates numerical energy in switching
  converters). The step is fixed or adaptive (local truncation error control of capacitor voltages
  and inductor currents, step rejection) and always ends on the output instant, the controller
  sampling instants, PWM edges, dead-time ends and source edges; diode, transistor-channel and
  comparator commutations are located by interpolating the controlling quantity and repeating the
  step up to the crossing, so switching is not quantized to the step grid. Ideal /
  piecewise-linear switches and diodes whose on / off states are iterated until consistent with the
  solution (PESLite style) remain the fallback, Newton iteration with junction limiting for Shockley
  diodes, DC operating point and AC small-signal sweep. The LU factors are reused while the matrix
  does not change.
* **Elements**: resistor, capacitor, inductor, coupled inductors, transformer (leakage / magnetizing)
  and ideal transformer, DC / sine / pulse / PWM / `FnSpec` voltage and current sources, the four
  controlled sources, diode, ideal switch, MOSFET and IGBT, half bridge, H-bridge and three-phase
  inverter, DC motor, PMSM, induction motor, FOC / V/Hz / DC-drive controllers, voltmeter,
  ammeter, impedance probe, circuit setup. Wiring: pins (red) → circuit nodes, the node of an
  Electrical Ground is 0 V; signal ports (grey) join controllers, converters and machines.
* **Semiconductors** (`devices.rs`, after transistordatabase): `R_ds,on(Tj)` or `V_ce0(Tj) + r_ce·i`,
  body / free-wheeling diode `V_f + r_d·i`, switching energies `E_on`, `E_off`, `E_rr` scaled with
  current, blocking voltage and temperature, a Foster junction-to-case impedance plus a heat-sink
  stage (junction temperature with feedback), conduction curves linearized by least squares, and
  generic built-in presets (order-of-magnitude values, not manufacturer data). Channels: `V_ds`,
  current, `Tj`, conduction loss, average switching / total loss, energies; converters add totals.
* **Drives** (`machines.rs`, `control.rs`, after motulator): PMSM (dq flux states, saliency),
  induction machine (inverse-Γ), PM DC machine; they enter the circuit as a Norton equivalent per
  step (the linear state equations discretized with the same companion coefficients as the circuit,
  rotor speed held over the step). Carrier PWM with dead time, SPWM / SVPWM / DPWM, averaged or switching converters,
  FOC (speed PI, MTPA, current PI with decoupling, voltage limit, field weakening), open-loop V/Hz
  with ramp and boost, cascaded speed / current PI for a DC motor.
* **Grid converters and DC-DC** (`control.rs`): the *Active Front-End Controller* (voltage-oriented
  control of a three-phase PWM rectifier: synchronous-frame PLL on the sensed grid voltages, DC link
  voltage PI giving the d-axis current reference through the power balance, dq current PI loops with
  feed-forward and decoupling, SVPWM; converter currents are taken from the leg devices) and the
  *Dual Active Bridge Controller* (output voltage PI → output current command → phase shift D of the
  secondary bridge from I = n·V₁·D(1 − D)/(2·f·L)). The H-bridge has an open-loop *Square wave
  (phase shift)* mode (±V_dc at 50 % duty, adjustable delay against a common switching clock); a
  carrier phase change is taken over mid-way between two edges so that no glitch pulse appears.
* **Studies**: *Transient* — the circuit advances in sub-steps inside every Chrono step; *Static* —
  DC operating point; *Steady State* — AC sweep (amplitude, phase and dB spectra of voltages and
  currents, impedance probes) of the sources' AC magnitude / phase. A model without Chrono parts is
  a pure circuit simulation.
* **Coupling**: a motor's shaft port wired to a Chrono shaft creates an externally driven
  `ChShaftsAppliedTorque` (bridge function `omp_shaft_torque_set`); the mean motor torque of the
  circuit sub-steps is applied each step and the shaft speed (with its acceleration for
  prediction) is read back — one Chrono step of lag.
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
* Limitations: PWM edges are quantized to the circuit step (resolved with `Steps per switching
  period` in Run Setup); AC analysis does not include the three-phase machines; the DC
  operating point of switched converters uses the average gate drive and is meaningful for
  non-switching circuits only; machine / controller models are linear (no saturation).

## Heat transfer (lumped thermal network)

Components of kind `th_*` (library folder *Heat transfer*, `omp/src/thermal_net.rs`) model heat
dissipation without finite elements, and couple circuits to thermal FE parts.

* **Components**: Thermal Mass (C, or m·c_p), Fixed Temperature T(t), Heat Flow Source P(t),
  Conduction (R, G or k·A/L between ports a and b), Convection (h·A to the node on *fluid*, or to
  T_f(t) when that port is open), Radiation (ε·F·σ·A·(T⁴ − T_env⁴) to the node on *env*, or to
  T_env(t)). Heat ports (orange) wired together form a node; temperatures are in kelvin.
  Coolant Flow (a directed stream *in* → *out* that carries ṁ·c_p·T of the upstream node into the
  downstream node, upwind; flow rate in L/min times a pump-speed function, fluid ρ and c_p, optional
  pump losses added to the fluid; sections of a series loop name the pump in *Same flow as* and
  follow its flow). Wire Thermal Masses (well-mixed coolant volumes) and Coolant Flows into a ring
  to model a liquid cooling loop.
* **Electrical loads**: resistors, inductors, diodes, MOSFETs, IGBTs and motors have a heat port.
  Wired, their losses flow into the node and their temperature (for power devices the case
  temperature, the junction adds the junction → case Foster stages) comes back from it.
* **FE coupling**: a heat port wired to a painted surface (connection area) of a multiphysics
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

## Gas dynamics, combustion and engines (Cantera)

Components of kind `gas_*` (library folder *Gas dynamics, combustion & engines*, physics filter
*Fluids & combustion*, `omp/src/gas/`) form a network of gas volumes, pipes and flow elements that
runs inside the Transient study, co-simulated with Chrono, and is analysed as a plane-wave
acoustic network in the Steady State study. Gas ports (cyan) carry pressure, temperature,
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
  transfer), *Combustor* (volume + fuel injector + chemistry: gas turbine, ramjet and burner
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
  ramjet / scramjet combustors. With a feed, the injected reactants are treated as a stratified
  fresh layer: they react only once a shock compresses a cell above 2.5× its refill pressure, not
  by mixing with the products left in the cell (a 1D annulus would otherwise relight instantly).
* **Flow elements**: *Orifice / Throttle* (isentropic compressible orifice flow, choked, opening
  f(t)), *Valve* (time function or cam profile over the crank angle of a shaft, check valve),
  *Nozzle* (converging / con-di, exit Mach from the area ratio, thrust ṁ·u_e + (p_e − p_b)·A_e on a
  Chrono body), *Turbo Compressor* (Moore–Greitzer characteristic scaled with the tip speed, duct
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
  closes near −140). Coupling: the *crank* port on a Chrono shaft (the indicated torque
  (p − p_crankcase)·A·dx/dθ drives it, its angle times the cycle), or the *piston* port on a
  Chrono body moving in the bore (the gas force pushes it, *block* takes the reaction: engine
  mounts, 3D slider-cranks); unconnected, the crank turns at a given speed. Metrics of the last
  complete cycle: net IMEP, indicated work / power / efficiency, peak pressure and its angle, CA50.
* **Co-simulation**: every Run Setup step, shaft angles / speeds / accelerations and piston
  positions are read from Chrono; the network sub-steps over the step (acoustic CFL, volume
  throughput and orifice stiffness limits) with the kinematics extrapolated inside the step; the
  mean torques, piston forces and thrusts of the step act on Chrono during its step. Compressor
  and turbine shaft ports on one Chrono shaft form a spool (turbochargers, gas generators).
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
  pulse detonation tube.

## Chemistry (Cantera)

Components of kind `chem_*` (library folder *Chemistry (Cantera)*, physics filter *Chemistry*,
`omp/src/chem/`) are stand-alone chemistry, mixture and transport studies in the spirit of
Cantera's own examples. Each carries its own mixture (mechanism, fuel–air at an equivalence ratio,
air, burned products or explicit fractions; temperature, pressure) and runs on its own: a model of
`chem_*` components needs no Chrono system and ignores the study type. They cannot be combined
with other physics in one model. Sweeps give x–y curves (new **📉 Curves** results tab: curves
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
* **Reactor Time History**: adiabatic constant-pressure or constant-volume reactor: T, p, ρ and
  species mole fractions versus time; the ignition time is a metric.
* **Examples** (topics *Equilibrium*, *Thermodynamic properties*, *Transport properties*,
  *Ignition*, *Flames*, *Reactors*): CH4–air flame temperature and equilibrium composition
  (HP and UV), dissociation of air up to 6000 K, thermodynamic properties of air (frozen and
  equilibrium), transport properties of air, ignition delay of H2 and CH4 (Arrhenius plot),
  laminar flame speed of CH4–air and H2–air versus φ, and a constant-pressure H2–air reactor.
  All but the equilibrium and frozen-property studies need Cantera (`scripts/build_cantera.sh`).
* **Engine control** (`gas/engine.rs`): spark-ignition engines are built from
  * **Throttle Body** — butterfly valve, A = (π d²/4)(1 − cos θ / cos θ₀) + idle bypass, position
    from a time function or the ECU through a first-order actuator (drive-by-wire);
  * **Fuel Injector** — timed by the cylinder wired to its `cyl` port: pulse width = fuel mass /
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
    speed table with load correction plus an offset for timing studies. Channels: speed, pedal,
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
  for its profile along x (with the min / max envelope of the run) and its x–t wave diagram. Very
  short runs play in slow motion.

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
  obstacles (circles / polygons / rectangles, spheres, a box) and walls with rigid / soft /
  impedance / velocity / absorbing conditions, point sources, an incident plane wave and
  microphones; the WBM examples built from them reproduce the WBM application's models
  (regression test).
* **Acoustics (WBM)**: sound radiated by the part wired to its *body* port — a **rigid body** (the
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
in their own library group.

## Notes on solvers

* Direct solvers (SparseQR / SparseLU) treat clutch, brake and freewheel friction limits as
  rigid (no slip). Use ChSolverBB / APGD / PSOR (rigid and shaft systems; torsion springs are
  then explicit) for slipping clutches; the model check warns about this.
* Run Setup also offers ChSolverPardisoMKL (Apple Accelerate on Apple Silicon) / ChSolverMumps,
  the **contact method** — SMC (smooth penalty; stiff contact and Hertz / Hooke / Flores / plain
  Coulomb force models) or NSC (non-smooth complementarity, as in demo_MBS_bricks / friction /
  conveyor / feeder / collisionNSC and demo_FEA_contacts_NSC; needs ChSolverBB / APGD / PSOR, or
  ADMM with FEA) — and the collision envelope / margin.
* Wheeled Chrono::Vehicle models contain redundant constraints: use SparseQR (enforced by the model
  check). Tracked vehicles factorize much faster with SparseLU.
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
  `claude-haiku-5-5`) or an **OpenAI-compatible** endpoint (OpenAI, **Ollama** `http://localhost:11434/v1`,
  **LM Studio** `http://localhost:1234/v1`, OpenRouter, vLLM, ...; the model must support tool calls), the
  model name, base URL and API key. With the key field empty the environment variables
  `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` (or `OMP_LLM_API_KEY`) are used; local servers need no key.
  The third provider, **Signed-in agent (ACP)**, needs no key at all: the app is an
  [Agent Client Protocol](https://agentclientprotocol.com) client and starts a coding agent
  (**Claude Code**, **Codex**, **Gemini CLI**, or any ACP agent via a custom command) that uses
  the account you are already signed in with (sign in once in a terminal: `claude` / `codex login` /
  `gemini`). The agent gets `omp-mcp` as its MCP server, so it edits the open model through the
  same tools (the MCP endpoint must be on; the chat offers to turn it on) and its tool calls show in
  the chat. One agent process serves a conversation (**🗑 Clear** ends it). The app answers the agent's
  permission requests itself: OpenMultiPhysics tools are allowed, anything else (shell, files) is
  refused. Defaults: `npx -y @zed-industries/claude-agent-acp`, `npx -y @zed-industries/codex-acp`,
  `gemini --experimental-acp` (editable; Node.js is needed for `npx`). "Use the signed-in account"
  hides the agent's API-key environment variables so its login, not a key, pays for the requests.
  Settings (and a stored key, readable by your user only) live in the user config folder
  (`~/Library/Application Support/OpenMultiPhysics/assistant.json` on macOS,
  `~/.config/openmultiphysics/` on Linux, `%APPDATA%\OpenMultiPhysics\` on Windows; `OMP_CONFIG_DIR`
  moves it), never in model files. The assistant runs its tool loop on a background thread; every edit
  is applied on the UI thread as an ordinary model change, so it shows on the map at once and **Undo
  (⌘/Ctrl+Z) reverts it**. A study run by the assistant also opens in the Results view.
* **MCP server `omp-mcp`**: a [Model Context Protocol](https://modelcontextprotocol.io) server over
  stdio (JSON-RPC 2.0; protocol revisions 2025-11-25, 2025-06-18, 2025-03-26, 2024-11-05; `initialize`,
  `tools/list`, `tools/call`, `ping`; `notifications/cancelled` stops a running study). It is built with
  the other binaries (`cargo build --release -p omp --bins`) and shipped next to `omp` in the packages.

### Connecting an MCP client

Replace `/path/to/omp-mcp` by the real path (the **ⓘ Info** tab of the assistant window shows the
configuration for your installation with copy buttons; `omp-mcp --print-config` prints it too).

```bash
# Claude Code
claude mcp add --scope user openmultiphysics -- /path/to/omp-mcp
```

```jsonc
// Claude Desktop: claude_desktop_config.json (Settings > Developer > Edit Config; restart afterwards)
//   macOS: ~/Library/Application Support/Claude/   Windows: %APPDATA%\Claude\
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
| `list_components`, `describe_component` | search the component library; ports (domain, owner / connector) and attributes (type, unit, choices, default, help) of a kind |
| `model_summary`, `get_component`, `validate_model` | compact model overview (study, cases, components with non-default attributes, connections); one component in full; model-check issues |
| `add_component`, `remove_component`, `rename_component` | place a component (with attributes and an optional connection in the same call), delete, rename |
| `set_params`, `set_param` | set attributes: numbers, vectors, booleans, choices (case-insensitive), `"[param]"` case-parameter references, functions (`"sine(1, 5)"`, `{"type":"step",...}`, tables); values are checked against the library before anything changes |
| `connect`, `disconnect` | wire ports (chosen automatically when unambiguous; domains and model rules checked, valid pairs listed otherwise) |
| `set_study`, `set_model_info` | study kind, time range, integrator, solver, gravity, modal and frequency-sweep settings, contact settings |
| `set_case_param`, `remove_case_param`, `add_case`, `update_case`, `remove_case` | parametric cases |
| `arrange_layout` | tidy the model map |
| `run_study`, `get_results` | run the active cases (cancellable); compact results: channel final / min / max, modes, spectrum peaks, metrics, errors and log tail; time series on request |
| `list_examples`, `load_example`, `new_model`, `open_model`, `save_model` | example models and model files |

Results are kept short on purpose (constant channels are counted, not listed; long output is clipped).
Finite element part geometry and meshing are edited in the app's FE part editor, not through the tools.

### Example prompts

* "Load the slider-crank example, run it, and tell me the piston's maximum velocity."
* "Build a 2 kg mass on a 5000 N/m spring and a 20 N·s/m damper, released from 0.1 m. Run 2 s and report the oscillation frequency."
* "Make the damping a case parameter with 10, 20 and 40 N·s/m as three cases, run them and compare the peak displacement."
* "Find the first five natural frequencies of a 1 m steel cantilever beam, 20 mm square (modal study)."
* "Check my model for errors and fix them."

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
| Circuit losses into a heat port | resistor temperature, heat flow | 10 V on 10 Ω through 1 K/W → 310 K, 10 W |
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
  components with a heat port glow with their dissipation; open convection / radiation pins show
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
