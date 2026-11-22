# OpenMultiPhysics (`omp`)

A system builder and post-processor for multibody / multiphysics models, written in Rust,
with **all physics done by [Project Chrono](https://projectchrono.org)** (Chrono::Core,
Chrono::FEA, Chrono::Modal, Chrono::Multicore, Chrono::Vehicle and Chrono::Peridynamics, bundled
in `../chrono`) and steady-state acoustics by the wave based method (the WBM crate in `../wbm`).

You place 0D, 1D, 2D and 3D components on a 2D **model map**, wire their ports together, set
their attributes, and run a transient, static, modal or steady-state frequency-domain study.
Results open in a separate **results view** with plots (time or FFT), frequency-response and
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
```

## Building

```bash
scripts/build_chrono.sh          # once: Chrono core + modal + vehicle (+ vehicle models) into build/chrono
cargo run --release -p omp       # GUI
cargo run --release -p omp --bin omp-cli -- list
cargo run --release -p omp --bin omp-cli -- run slider_crank     # run an example headless (number or id)
cargo run --release -p omp --bin omp-cli -- check model.json     # model check only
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

Optional: **OpenCASCADE** for CAD import (STEP / IGES / BREP), e.g. `brew install opencascade`.
CMake finds it automatically (or set `OMP_OCC_DIR=<occt>/lib/cmake/opencascade`); without it the
bridge builds normally and the model check explains that CAD files need OpenCASCADE.

## Portable packages (CI)

`.github/workflows/build.yml` builds Chrono, the bridge and both executables for Linux (x86_64),
Windows (x86_64) and macOS (arm64, x86_64) on every push and uploads one archive per platform
as a workflow artifact; pushing a tag `v*` also publishes them as a GitHub Release. Each archive is
self-contained: `omp` / `omp-cli`, `lib/` (Chrono, the bridge, OpenCASCADE and the other shared
libraries; next to the executables on Windows) and `data/` (Chrono vehicle data). `scripts/package.sh`
assembles the package locally after `scripts/build_chrono.sh` and `cargo build --release -p omp --bins`.
The data folder is found next to the executable (`OMP_CHRONO_DATA` overrides it).

## Workflow

| View | Purpose |
|---|---|
| **3D views** | Models, previews, thumbnails and results are rendered by a z-buffered software rasterizer (exact occlusion, smooth shading), with labels, arrows and legends drawn on top. Floors and vehicle terrains are drawn (SCM soil with its ruts, sampled every frame around the vehicle); the "ground" checkbox hides them. |
| **Model Map** | Component library (left; dimension → category tree, plus a separate **Vehicle** group), canvas and attribute editor (right). **Drag a library item onto the map** (or click it, then click the map). **Connecting:** drag from a port (generous pick radius) or from the border of a box and release anywhere on another box — the line attaches where you drew it, on any side of either box; drop on a port to choose that port. In **🔗 Edit connections** mode, click a component and then another one (or drag between them): the line attaches to the facing sides of the two boxes (shortest line, kept facing when the boxes move). The ports are chosen automatically when the pair is clear (e.g. the next free end of a joint), otherwise a popup asks for them. Click a line to edit it in the attribute panel: the port on each component (only compatible ports are offered), the sides it attaches to, bend points. **Tidy lines** attaches every line to facing sides. Drag a port onto a side of its own box to move it; drag a box's bottom-right corner to resize it; right-click → Set image… to show your own PNG / JPEG in the box. Drag a line to add a bend point, double-click a bend point to remove it. Right-click for duplicate / delete / straighten / reset ports / notes. **⌘/Ctrl+Z** undo, **⌘/Ctrl+Shift+Z** or **⌘/Ctrl+Y** redo. The **🧊 3D preview** button opens the assembled model in 3D. |
| **Model check** | Validation rules run while you edit: issues are badges on the map and listed in the bottom panel; a connection that would create an error is refused with the reason. Runs are blocked while errors remain. |
| **Example Library** | 121 examples with 3D thumbnails (model-map sketches for 0D models): ports of Project Chrono demos and the 34 original WBM acoustics examples, searchable and grouped by topic. |
| **Help** | Every attribute and Run Setup field has an ⓘ info icon (meaning, formula, Chrono class / method). **📖 Component documentation** in the attribute editor opens the reference page of the component; Help → Documentation opens the manual with the full component reference. |
| **Case Setup** | Parametric cases. Click `[ ]` next to any numeric attribute to turn it into a case parameter `[name]`; each column is a case. Active cases run in parallel. |
| **Run Setup** | Three sections. **Study settings**: study type (transient / static / modal / steady state (frequency domain)) with its time range and step, number of modes, damped modes, frequency sweep (range, number of points, linear or logarithmic, structural loss factor), static pre-load. **Integrator & solver settings**: Chrono integrator (Euler implicit linearized, Euler implicit, HHT, Newmark), solver (SparseQR, SparseLU, Pardiso MKL / Apple Accelerate, MUMPS, ADMM, Barzilai-Borwein, APGD, PSOR), Chrono::Multicore (Auto / On / Off, with the system the model will run on) and OpenMP threads. **Global physics settings**: gravity, contact method and SMC contact model, collision envelope and margin. |
| **Results** | Channel tree per component; plots grouped by unit (time histories or FFT), cases overlaid; 3D animation colored by a quantity chosen in a dropdown that lists only what the result contains — displacement, von Mises stress, temperature, or the named scalar field (e.g. *electric potential [V]*) — (selectable colormap, smooth shading, follow camera for vehicles) with **force and moment vectors** at every joint and contact (auto-scaled, scale factor, full vector or x / y / z component); mode table and mode-shape animation; acoustic spectra; **3D field viewer** (Fields tab); summary with metrics; log; CSV export. |
| **Files** | Models are JSON (`.omp.json`); **File → Save with results** writes the model and its results to one compressed `.ompr` file, which File → Open restores (model and results). Unsaved changes are confirmed before New / Open / example / quit. |

### Library organisation

Each dimension (0D, 1D, 2D, 3D) is split into **Rigid bodies**, **Flexible bodies**,
**Connections**, **Boundary conditions**, **Additional analysis** and **Vehicle systems**.
Components that apply to several dimensions (supports, loads, joints) are listed in each.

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
  acceleration amplitude (ω²|x|) for displacements (Spectra tab). **Operating deflection shapes**
  at the response peaks appear in the Modes tab.
* **Acoustics.** An Acoustics (WBM) analysis in radiation mode uses the complex surface velocities
  of the connected rigid body or FE Solid Part at the study's frequencies (no Fourier transform).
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
* **Microphones**: one point, a typed list of points, a line array or a circular arc array per
  Microphone component (one SPL spectrum per point).
  Results: SPL at microphones, radiated power and sound power level, and complex pressure fields
  on cut planes and boundary surfaces at selected frequencies. The **Fields** tab (after the WBM
  application's 3D view) shows them as Re / Im / magnitude / SPL / phase with colormaps, automatic
  or manual range and a time-harmonic animation; it is generic for any complex field on a mesh.
* **Point probe**, **relative motion probe**, **energy monitor**.
* Channels include body pose (position, Euler angles, quaternion), velocities, accelerations,
  angular accelerations, contact forces and torques, kinetic and potential energy; joint
  reactions (components and magnitudes) and relative displacements / rotations; spring,
  motor, actuator and power-train outputs; FE node-set mean and maximum displacements,
  temperatures and scalar fields, von Mises stress; vehicle states, driver inputs, engine,
  gear and per-wheel tire forces and slips.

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
| Meshing a plate with a hole too coarsely | surface nodes on the surface | jagged boundary removed / reported |
