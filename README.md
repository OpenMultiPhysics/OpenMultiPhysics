<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-wordmark-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/logo-wordmark-light.svg">
    <img alt="OpenMultiPhysics" src="assets/logo-wordmark-light.svg" height="84">
  </picture>
</p>

<h3 align="center">Open-Source, GPU-Accelerated Multiphysics &amp; System Simulation for Engineers, Researchers, and AI Agents</h3>

<p align="center">
  <a href="LICENSE-MIT"><img alt="License: MIT OR Apache-2.0" src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue?style=flat" height="20"></a>
  <img alt="Platforms: Linux | macOS | Windows" src="https://img.shields.io/badge/platforms-Linux%20%7C%20macOS%20%7C%20Windows-lightgrey?style=flat" height="20">
  <a href="BENCHMARKS.md"><img alt="Open V&amp;V Scorecard: 19/19 Meets Criterion" src="https://img.shields.io/badge/Open%20V%26V%20Scorecard-19%2F19%20meets%20criterion-brightgreen?style=flat" height="20"></a>
  <img alt="Components: 392" src="https://img.shields.io/badge/components-392-teal?style=flat" height="20">
  <img alt="Examples: 773" src="https://img.shields.io/badge/examples-773%20built--in-orange?style=flat" height="20">
  <img alt="MCP Tools: 168" src="https://img.shields.io/badge/AI%20%2F%20MCP%20tools-168-purple?style=flat" height="20">
</p>

<p align="center">
  <a href="#coupled-multiphysics-examples">Demos</a> •
  <a href="#internal-combustion-engines--simulated-exhaust-audio">Engine Audio</a> •
  <a href="#physics-domains--solver-methods">Solvers</a> •
  <a href="#why-openmultiphysics-in-20262027">2026/2027 Highlights</a> •
  <a href="#application-areas">Applications</a> •
  <a href="#open-vv-accuracy--performance-scorecard">Scorecard</a> •
  <a href="#documentation--physics-guides">Physics Docs</a> •
  <a href="#building-from-source">Build Instructions</a> •
  <a href="#contributing">Contributing</a> •
  <a href="BIBLIOGRAPHY.md">Bibliography</a>
</p>

---

**OpenMultiPhysics** unifies 0D/1D system modeling and 2D/3D continuum physics inside one fast, self-contained Rust desktop application, headless CLI, Python SDK (`pyomp`), web portal, and MCP server. Built to be **multi-platform and hardware-agnostic**, it runs natively on **Linux, macOS (Apple Silicon), and Windows** across **Apple Metal, Vulkan, DirectX 12, and optional CUDA GPUs** alongside multi-core CPUs (Apple Accelerate, Intel oneMKL, pure-Rust `faer` &amp; Rayon) — avoiding OS, cloud, and GPU vendor lock-in while delivering fast local solves across laptops, desktops, and compute nodes.

For **scriptable and agent-assisted engineering workflows**, OpenMultiPhysics embeds a built-in **LLM assistant** (Anthropic, OpenAI-compatible APIs, or private local Ollama / LM Studio models) and native **ACP &amp; MCP connectors** — letting signed-in coding agents (Claude Code, Codex, Antigravity) and external MCP clients (Claude Desktop, Cursor, custom pipelines) author geometry, wire components, run sweeps, optimize designs, render 3D scenes, and inspect results through **168 structured tools** live in the open window with full undo/redo. Everything an engineer, researcher, student, or AI agent needs locally is **100% open source under `MIT OR Apache-2.0`** — with **zero local CPU-core caps, zero GPU licensing gates, and open file formats throughout**.

---

## Coupled Multiphysics Examples

Every animation below is simulated and path-traced directly by OpenMultiPhysics (`omp-cli render --preset pt --spp 256 --env studio,ground=catcher --video gif`) with zero external rendering software. All wall-clock solve times were measured on an **Apple M4 Max MacBook Pro (14-core CPU, 36-core GPU)** (`--release` profile):

<table>
  <tr>
    <td width="50%" align="center">
      <img src="assets/demos/klippel_woofer.gif" alt="Large-Signal Woofer Vibro-Acoustics" width="100%"><br>
      <strong>Large-Signal Woofer &amp; Vibro-Acoustics</strong> (<code>klippel_nonlinear_woofer_binaural</code>)<br>
      <sub>Voice-coil electro-mechanics + thermal compression + WBM acoustic radiation (0.05&times; playback, 135 frames)</sub><br>
      <sub><strong>Sim duration:</strong> 0.20 s &nbsp;&bull;&nbsp; <strong>M4 Max wall time:</strong> 1.03 s</sub>
    </td>
    <td width="50%" align="center">
      <img src="assets/demos/robot_arm6_pick_place.gif" alt="Six-Axis Robot Pick and Place" width="100%"><br>
      <strong>Six-Axis Robot Pick and Place</strong> (<code>robot_arm6_pick_place</code>)<br>
      <sub>6-DOF articulated manipulator with FOC PMSM joint drives, PID loops &amp; physical SMC parallel-jaw grasp</sub><br>
      <sub><strong>Sim duration:</strong> 7.80 s &nbsp;&bull;&nbsp; <strong>M4 Max wall time:</strong> 4.42 s</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="assets/demos/cfd_drone.gif" alt="5-Domain Electric Quadcopter Take-Off" width="100%"><br>
      <strong>5-Domain Electric Quadcopter Take-Off</strong> (<code>cfd_drone</code>)<br>
      <sub>GPU LBM 3D rotor airflow volume + spinning rotors + PMSM drives + ESCs + battery thermal + aeroacoustics</sub><br>
      <sub><strong>Sim duration:</strong> 0.80 s &nbsp;&bull;&nbsp; <strong>M4 Max wall time:</strong> 76.8 s</sub>
    </td>
    <td width="50%" align="center">
      <img src="assets/demos/ev_battery_crush.gif" alt="EV Battery Pole-Impact Crush to Thermal Runaway" width="100%"><br>
      <strong>EV Battery Pole-Impact Crush &amp; Runaway</strong> (<code>ev_battery_pole_impact_crush</code>, super-critical 1500 kg)<br>
      <sub>3D elastoplastic indentation &rarr; internal short &rarr; 4-stage Arrhenius thermal runaway &amp; venting (slow-motion playback)</sub><br>
      <sub><strong>Sim duration:</strong> 0.85 s &nbsp;&bull;&nbsp; <strong>M4 Max wall time:</strong> 3.90 s</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="assets/demos/aeroelastic_wing_flutter.gif" alt="3D Aeroelastic Wing Flutter FSI" width="100%"><br>
      <strong>3D Aeroelastic Flexible Wing Flutter</strong> (<code>aeroelastic_wing_flutter_vg</code>, 16 m/s)<br>
      <sub>Two-way GPU LBM airflow volume + Reissner shell FEA fluid–structure interaction</sub><br>
      <sub><strong>Sim duration:</strong> 1.10 s &nbsp;&bull;&nbsp; <strong>M4 Max wall time:</strong> 56.2 s</sub>
    </td>
    <td width="50%" align="center">
      <img src="assets/demos/virtual_welding_cell.gif" alt="Virtual Robotic Welding and Manufacturing Cell" width="100%"><br>
      <strong>Virtual Robotic Welding &amp; Manufacturing Cell</strong> (<code>mfg_virtual_welding_cell_flagship</code>)<br>
      <sub>IEC 61131-3 PLC + 6-axis welding robot + VBD tarp + Goldak thermal FEA + thermal vision + AMR LiDAR &amp; conveyor</sub><br>
      <sub><strong>Sim duration:</strong> 2.00 s &nbsp;&bull;&nbsp; <strong>M4 Max wall time:</strong> 6.95 s</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="assets/demos/mpm_excavation.gif" alt="GPU MLS-MPM Granular Soil Excavation" width="100%"><br>
      <strong>GPU MLS-MPM Granular Soil Excavation</strong> (<code>mpm_bucket_mesh_excavation</code>, 20k particles)<br>
      <sub>Cross-vendor GPU Drucker–Prager continuum sand two-way coupled to curved blade mesh</sub><br>
      <sub><strong>Sim duration:</strong> 1.71 s &nbsp;&bull;&nbsp; <strong>M4 Max wall time:</strong> 5.23 s</sub>
    </td>
    <td width="50%" align="center">
      <img src="assets/demos/chiplet_2p5d.gif" alt="2.5D Chiplet Interposer Thermal and CTE Warpage" width="100%"><br>
      <strong>2.5D Chiplet Interposer Thermal &amp; Warpage</strong> (<code>pcb_chiplet_2p5d_tsv_thermal_warpage</code>)<br>
      <sub>DELPHI chiplet stack + TSV thermal spreading + micro-bump fatigue + 3D thermo-elastic CTE warpage</sub><br>
      <sub><strong>Sim duration:</strong> 2400 s &nbsp;&bull;&nbsp; <strong>M4 Max wall time:</strong> 1.28 s</sub>
    </td>
  </tr>
</table>

> Reproduce animations locally, e.g.:
> `omp-cli render cfd_drone --run --preset pt --spp 256 --volume speed --no-cfd-box --camera-path follow:Airframe:0.44,-0.55,0.28 --env studio,ground=catcher --video gif --out cfd_drone.png`
> `omp-cli render mfg_virtual_welding_cell_flagship --run --preset enhanced --spp 64 --video gif --out virtual_welding_cell.png`

---

## Internal Combustion Engines &amp; Simulated Exhaust Audio

OpenMultiPhysics natively models **0D/1D internal combustion engines** by coupling shock-capturing quasi-1D compressible Euler gas exchange (HLLC/HLLE, MUSCL–Venkatakrishnan, SSP-RK2), [Cantera](https://cantera.org) v3.2 thermochemistry (`gri30.yaml` or custom mechanisms), Wiebe / finite-rate combustion with knock-integral tracking, Woschni / Hohenberg wall heat transfer, port fuel injection with wall-film transport, closed-loop ECU control (drive-by-wire throttle, speed-density fueling with closed-loop $\lambda$ trim, spark maps, idle PI, rev limiter, deceleration fuel cut-off), cam-driven valvetrains, and Project Chrono crankshaft mechanics — and synthesizes **48 kHz WAV exhaust audio directly from simulated tailpipe pressure waves** (`omp-cli audio`).

### Single-Cylinder SI Engine (`gas_engine_single`)

0.5 L · 86×86 mm · CR 10 · premixed $\text{CH}_4$–air · Wiebe + Woschni · 4 pipes (360 FV cells) · Chrono flywheel &amp; dyno · **Sim:** `3.47 s` · **M4 Max wall time:** **`44.40 s`**

https://github.com/user-attachments/assets/024154a6-458c-46f1-9444-2647df9fc552

### Inline-Four SI Engine with ECU (`gas_engine_i4_ecu`)

2.0 L I4 · firing `1-3-4-2` · DBW throttle, PFI wall film, closed-loop $\lambda$, DFCO · 12 pipes (470 FV cells) · idle → 70% tip-in rev → idle · **Sim:** `5.50 s` · **M4 Max wall time:** **`57.70 s`**

https://github.com/user-attachments/assets/91b3a841-9b5f-4326-8899-4391badb8373

### Cross-Plane V8 with ECU &amp; Dual Exhaust (`gas_engine_v8_ecu`)

5.7 L 90° V8 · firing `1-8-4-3-6-5-7-2` · dual 4-into-1 banks (`90°/180°/270°` burble) · 23 pipes (990 FV cells) · idle → 55% throttle blip → DFCO · **Sim:** `3.00 s` · **M4 Max wall time:** **`108.21 s`**

https://github.com/user-attachments/assets/5102549a-0695-4a83-942a-b2bdd19affb1

> Export audio clips from any engine model or saved `.ompr` archive locally:
> `omp-cli audio gas_engine_single --source "TailPipe pressure b"`
> `omp-cli audio gas_engine_i4_ecu --source "TailPipe pressure mid"`
> `omp-cli audio gas_engine_v8_ecu --source "TailPipeL pressure a"`

---

## Physics Domains &amp; Solver Methods

Every domain below is natively co-simulated on one model map — combining exact analytical/direct linear algebra, GPU-accelerated continuum kernels, and adaptive multi-rate time integration:

| Physics Domain | Supported Solver Methods | Accuracy, Speed &amp; Engineering Highlights |
|---|---|---|
| **Multibody, Contact, Vehicles &amp; Robotics** | Project Chrono (Euler implicit, HHT, Newmark, symplectic Leapfrog, SMC/NSC contact, **Chrono::Multicore** OpenMP), **3D involute gears &amp; compliant TVMS / backlash bridge coupling**, hydroelastic SDF pressure-patch contact, Featherstone 6D RNEA/CRBA/ABA + analytical derivatives, spatial tendons | Double-precision Bullet collision; **0.003%** ISO thread axial load error, **< 0.01%** capstan tension error, **9.94&times;10⁻⁹ m** IK tracking; automatic multi-core scaling for large granular &amp; vehicle models; **60 Hz** interactive real-time mode &amp; bit-exact parallel `pyomp.VecEnv` RL |
| **Structural FEA, Composites &amp; Fracture** | Chrono::FEA (Euler/Timoshenko/IGA/ANCF beams &amp; shells, corotational/ANCF bricks, tets, moving Goldak volumetric heat source &amp; temperature-dependent thermal stress), peridynamics, **3-DOF solid &amp; mixed-DOF Craig–Bampton/Herting CMS**, **Zienkiewicz–Zhu SPR nodal stress recovery**, **Simo (1992) multiplicative finite-strain $J_2$ Johnson–Cook**, rank-preserving thermal buckling subspace iteration, pure-Rust 2D/3D `solid_*` (3D solid mortar/penalty contact, weld element birth, CZM, J-integral, CLT composites, Nitinol SMA), Apple Accelerate / Intel oneMKL Pardiso / `faer` + AMG / `wgpu` GPU Krylov | **0.0000%** static equilibrium, Timoshenko deflection, **`cantilever_modal` (consistent cubic-Hermitian beam mass)**, ASME Sec. VIII SCL &amp; NAFEMS R0031 CLT error; direct sparse solves on Apple Silicon &amp; x86_64 without extra solver licenses |
| **GPU Lattice Boltzmann CFD (`omp-lbm`)** | Pure-Rust CubeCL (`wgpu` Metal/Vulkan/DX12 + optional CUDA) `D2Q9` / `D3Q19` / `D3Q27` Esoteric Pull in-place LBM (`FP32` / `FP16S`), **compressible ideal-gas mode (`comp=1`, shock-capturing)**, **Latt–Chopard (2006) regularized open boundaries**, **Bouzidi (2001) curved-wall `IBB`**, **multi-direct-forcing `MDF` IBM**, Smagorinsky–Lilly LES, VOF free surface + Airy/JONSWAP waves, immersed-boundary FSI (staggered &amp; strong Aitken/IQN-ILS), thermal/species/MHD, Lagrangian particles | Memory-bandwidth-optimal shifted `FP16S` halves VRAM &amp; doubles throughput; performance-weighted heterogeneous **multi-GPU** domain decomposition across any vendor's GPUs; coupled directly to Chrono bodies, thermal nets, Cantera exhaust &amp; FW-H aeroacoustics |
| **GPU MPM &amp; VBD Continua (`omp-mpm`, `omp-vbd`)** | CubeCL GPU + Rayon CPU **MLS-MPM / APIC** (explicit &amp; implicit; Drucker–Prager sand, snow, Neo-Hookean, viscous) and atomic-free graph-colored **Vertex Block Descent (VBD / AVBD)** (cloth, Neo-Hookean tet solids, cables, spatial-hash self-collision &amp; IRLS friction) | **0.43 s** Metal GPU sand slump (`mass_err = 8.38e-8`, CPU/GPU parity `4.85e-7 m`); **1.26 s** Metal GPU nonlinear cloth drape with zero interpenetration; two-way SDF/mesh contact with Chrono rigid bodies |
| **Lagrangian SPH, 2D FVM &amp; 3D BEM** | Pure-Rust multi-core **DFSPH** &amp; **$\delta$-WCSPH** (`sph_*`, accelerated/Boussinesq **Adami–Hu–Adams** wall extrapolation, Carreau–Yasuda rheology, thermal, surface tension); 2D incompressible **FVM** (`SIMPLEC`/`SIMPLE`/`PISO`, **Kader 1981** thermal wall law, **Jasak 1996** non-orthogonal corrector, $k\text{-}\omega$ SST, GEKO, RSM, DDES, WALE LES, $S_N$ radiation, cavitation, RPI boiling); 3D potential-flow **BEM** (**Wilton/Newman** analytic near-field Rankine integrals &amp; **CHIEF** irregular-frequency suppression) | Meshless free-surface &amp; violent slosh FSI via SPH, RANS/LES/two-fluid boiling with discrete-adjoint shape optimization in 2D FVM, and irregular-frequency-free 3D wave hydrodynamics |
| **Electrical Circuits, Semiconductors, PCB &amp; Electrochemistry** | Pure-Rust MNA (TR-BDF2 / trapezoidal / BDF2, adaptive LTE, located switching events, Newton step-halving to `1e-15 s`, dense &rarr; `faer` sparse LU), EKV v2.6 MOSFETs, Gummel–Poon BJTs, FOC/V/Hz drives, KiCad 7–9 &amp; **IPC-2581 Rev B/C** L0–L3 PCB SI/PI/PDN, **PCB cavity optimization &amp; dedicated PCB viewer** + AC adjoints, **concentration-dependent DFN P2D/SPMe batteries** ($1 + \partial\ln f_\pm / \partial\ln c_e$) &amp; fuel cells | **0.0002%** RC transient &amp; **0.0006%** RLC AC resonance error; sub-10 ms L0 PCB rule/impedance checks to full 2.5D thermal/warpage &amp; AC-adjoint decap optimization; strong electro-thermal-mechanical coupling |
| **Magnetics, MHD, STOP Optics &amp; Full-Wave RF** | Pure-Rust 0D MMNA reluctance (PCHIP $B(H)$, Steinmetz/iGSE/Bertotti loss, Jiles–Atherton hysteresis), 2D planar/axisymmetric FEM + fixed-topology sliding-band mortar (**complex permeability $\tilde{\mu}_r = \mu' - j\mu''$**, **motional $\sigma(\mathbf{v}\times\mathbf{B})$ eddy advection**, Arkkio/MST/virtual work), 3D scalar &amp; $H(\mathrm{curl})$ Whitney edge FEM (tree-cotree gauge, Hiptmair–Xu AMS), Hartmann MHD FVM, 3D ray-traced Zernike/MTF STOP, **full-wave RF electromagnetics** (`FDTD` with CPML, `DGTD`, 2D/3D FEM, Floquet periodic boundaries, `MoM/BEM/PO` far-field &amp; RCS, transmission lines, Touchstone/vector-fitting networks, RF-thermal multiphysics), dedicated **RF** results viewer (Smith chart, polar radiation/RCS pattern, S-parameter preview, KPI strip), and native multi-port Touchstone (`.s1p–.s4p / .sNp`) export | **0.0000%** nonlinear M19 C-core saturation &amp; **0.0029%** 3D Helmholtz FEM accuracy; zero remeshing noise on rotating machines via sliding-band mortar; direct FE-to-optics STOP athermalization &amp; full-wave RF cavity/RCS/waveguide verification |
| **Heat Transfer, Radiation, AM &amp; Bioheat** | Implicit multi-rate lumped thermal networks (H211b adaptive step control), BVH ray-cast surface-to-surface gray-diffuse radiation (Oppenheim), 1D Stefan-front PCM &amp; moist air, JEDEC 2R / 7-port DELPHI, 4-stage battery runaway kinetics, induction hardening &amp; LPBF inherent-strain FEM, Pennes bioheat | **0.0000%** 3D FE conduction &amp; JEDEC JESD51-14 error; couples directly across electrical self-heating, FE temperature fields, CFD convective cooling, coolant loops, and gas walls |
| **Gas Dynamics, Combustion &amp; Propulsion** | Quasi-1D &amp; 2D/3D shock-capturing finite-volume Euler (HLLC/HLLE, MUSCL/Venkatakrishnan, SSP-RK2, double-flux multicomponent contacts, **Riemann mirror walls &amp; ghost LSQ**), [Cantera](https://cantera.org) v3.2 detailed kinetics / equilibrium / flames / ROS2 stiff ODEs, IC engines, turbo &amp; PD compressors, rocket nozzles | **0.0000%** muffler transmission loss &amp; **0.0000%** Cantera $\text{CH}_4$ PSR accuracy; captures shocks, detonation waves, surge, and detailed chemical kinetics coupled directly to crank mechanics and 3D CFD plumes |
| **Real-Fluid Refrigeration &amp; Liquid Hydraulics** | Pure-Rust multiparameter **Helmholtz EOS** (13 pure fluids + 4 **GERG-2008** blends) &amp; Cantera cryogens with dynamic/quasi-steady FV loops (AHRI 540, EN 14825 SCOP, frost/defrost); 1D hydraulic damped-Newton networks &amp; **Method of Characteristics (MOC)** water hammer with viscoelastic hoses &amp; Rayleigh–Plesset cavitation | **0.0000%** transcritical $\text{CO}_2$ (90 bar) first-law energy balance; zero C++ CoolProp dependency with millisecond tabulated property lookups; resolves column separation, pressure surges, and thermal transport |
| **Acoustics, Vibro-Acoustics &amp; Psychoacoustics** | **Wave Based Method (WBM)** Trefftz solver &amp; hybrid FE–WB (`wbm`, Accelerate / oneMKL sparse direct + parallel frequency sweeps), 1D thermoviscous TMM ducts, Rayleigh fluid-loaded radiation, modal-FE `vibroacoustic_cavity`, FW-H Formulation 1A / BPM rotor noise, **ISO 532-1:2017 Zwicker loudness** (pre-warmed filter bank, 240-bin synthesis), EPNL &amp; KEMAR binaural audio | **0.0000%** pulsating-sphere radiated power &amp; **0.0137%** ISO 532-1:2017 free-field 1 kHz 60 dB SPL Zwicker loudness (`4.0998` vs `4.09924 sone`); direct playback &amp; WAV synthesis of simulated sound fields |
| **Manufacturing, Virtual Commissioning &amp; PLC** | IEC 61131-3 PLC runtime (Structured Text, Ladder, SFC, function blocks, deterministic scan cycles &amp; live PLC GUI view), moving Goldak heat source &amp; weld element birth, 3D solid contact, AMR LiDAR localization, synthetic camera/thermal vision inspection | Co-simulate PLC logic, 6-axis robots, conveyors, CNC spindles, VBD fixtures, thermal FEA distortion &amp; AMRs in one closed-loop workcell (`mfg_virtual_welding_cell_flagship` + 17 manufacturing demos) |
| **Embedded B-Rep CAD, Optimization, TopOpt, PINO &amp; Inverse** | Embedded NURBS/B-rep CAD (`solidcraft` + `omp-cad` routing &amp; sim-ready assembly prep + `pyomp.cad` fluent builder + `fabkit` asset kits + optional OpenCASCADE + **out-of-process Gmsh/TetGen/custom CLI meshers**), **4-mode Topology Optimization** (MMC/MMV, Level-Set, SIMP/RAMP + Langelaar AM overhang + MMA/GCMMA, TPMS lattices, CAD geometry extraction &amp; map workflow driver), forward AD (`Dual64`/`DualC64`) &amp; exact discrete adjoints, pure-Rust `MlpPinn`, **Physics-Informed Neural Operator (`PinoModel`)** with zero-shot super-resolution, **Inverse Problems workflow** (sensor-based BC/IC estimation with credible intervals &amp; identifiability), GP / PCE / Co-Kriging / POD-DMD-OpInf ROMs, BO / CMA-ES / NSGA-II / UQ / EnKF-UKF | **0.0000%** signed-tetrahedron B-rep inertia accuracy; single-factorization exact adjoint sensitivities accelerate high-dimensional inverse design &amp; lights-out parametric CAD rebuilds by orders of magnitude |
| **Physically Based 3D &amp; Spectral Rendering** | Native `wgpu` GPU **Raster**, **Enhanced** (ray-traced shadows/AO/reflections + à-trous denoiser), progressive **Path Traced / Offline** (compute BVH &amp; hardware ray queries, **4-wavelength hero spectral PBR** transport `pt_spectral.wgsl`, Cauchy dispersion, thin-film iridescence, **Hapke planetary regolith BRDF**, anti-flash playback, Woodcock volume ray-marching, water/glass refraction, CC0 HDRIs, HUD telemetry/legend compositor, 16-bit PNG / 32-bit OpenEXR AOVs, GIF/MP4, optional Intel OIDN) | High-resolution, legend-accurate visualizations &amp; flicker-free animations directly inside the GUI, CLI (`omp-cli render`), and MCP tools — no external post-rendering pipeline required |

---

## Purpose &amp; Project Goals

Modern products — 800 V electric powertrains, liquid-cooled AI compute pods, eVTOL aircraft, humanoid actuators, 2.5D chiplet packages, and offshore wind turbines — fail at the **interfaces between physics domains**, not inside isolated silos. Traditional CAE stacks split those domains across incompatible tools, proprietary binary formats, and per-core licensing walls that stall rapid iteration and block automated AI design loops.

OpenMultiPhysics is built around five core goals:

1. **True Strong &amp; Modular Multiphysics on One Canvas:** Wire **392 components** across **14 physical interface domains** (Mechanics, Shafts, Vehicles, Acoustics, Electrical, Magnetic, Signal, Heat, Gas, Fluid, Refrigerant, Valvetrain, Liquid, Duct) and **0D/1D/2D/3D** fidelities on one visual model map — backed by [Project Chrono](https://projectchrono.org), [Cantera](https://cantera.org), pure-Rust PDE/circuit/magnetics/EOS solvers, and GPU continuum kernels.
2. **Vendor-Neutral GPU Acceleration Everywhere:** Run Lattice Boltzmann CFD (`omp-lbm`), Material Point Method (`omp-mpm`), Vertex Block Descent (`omp-vbd`), sparse Krylov linear algebra (`omp::pde::gpu`), and path-traced rendering natively on **Apple Metal, Vulkan, DirectX 12, and optional CUDA** via CubeCL and `wgpu`.
3. **Scriptable, Differentiable &amp; Agent-Accessible:** Give engineers and coding agents structured programmatic control through **168 MCP tools**, built-in ACP agent integration, forward-mode AD &amp; discrete adjoints, pure-Rust PINNs/PINOs/surrogates, inverse BC/IC estimation, topology optimization, and vectorized Python RL (`pyomp.VecEnv`).
4. **Clean-Room Open Science &amp; Verifiable Accuracy:** Derive every constitutive law, solver, and correlation from peer-reviewed papers, textbooks, and open standards (documented in [`BIBLIOGRAPHY.md`](BIBLIOGRAPHY.md)) and verify continuously against closed-form analytical and public benchmark criteria ([`BENCHMARKS.md`](BENCHMARKS.md)).
5. **Zero Local Gatekeeping (`MIT OR Apache-2.0`):** Keep every physics solver, local CPU core, local GPU, Python binding, FMU export, VTKHDF/OpenUSD pipeline, and MCP server 100% permissive and open source.

---

## Why OpenMultiPhysics in 2026/2027

Built for practical engineering and automated simulation workflows:

| Pillar | Capabilities in OpenMultiPhysics |
|---|---|
| **Built-In Assistant, ACP &amp; MCP Automation** | **168 MCP tools** (`omp-mcp`, including CAD authoring, geometry, materials, PINO/ROM, inverse problems &amp; post-processing) plus a built-in chat assistant supporting signed-in **ACP coding agents** (Claude Code, Codex, Antigravity) and Anthropic / OpenAI-compatible / local Ollama &amp; LM Studio models — authoring, validating, running, optimizing, and rendering live in the GUI with full undo. |
| **Cross-Vendor GPU Physics** | Three pure-Rust CubeCL (`wgpu` Metal/Vulkan/DX12 + CUDA) GPU engines: **`omp-lbm`** (D2Q9/D3Q19/D3Q27, FP16S/FP32, LES, VOF free surface, Airy/JONSWAP waves, particles, MHD, weighted multi-GPU), **`omp-mpm`** (explicit/implicit MLS-MPM/APIC sand, snow, soft solids), and **`omp-vbd`** (graph-colored cloth, Neo-Hookean solids, cables, self-collision) — plus `wgpu` GPU CSR SpMV/CG/BiCGStab. |
| **Differentiable Physics, TopOpt, PINO &amp; Inverse** | Forward AD (`Dual64`/`DualC64`) and **exact discrete adjoints** across structural, thermal, Darcy–Brinkman fluid/CHT, nonlinear magnetics, Wirtinger RF/acoustics, and PCB PDN `Z(f)`. **4-mode Topology Optimization** (MMC/MMV, Level-Set, SIMP/RAMP + Langelaar AM overhang + MMA/GCMMA, graded TPMS Gyroid/Schwarz-P lattices, CAD geometry extraction &amp; map workflow driver). Pure-Rust **`MlpPinn`**, **Physics-Informed Neural Operator (`PinoModel`, Li et al. 2021)** with zero-shot super-resolution &amp; test-time optimization, **Inverse Problems workflow** (estimating boundary/initial conditions from sensors via PINN, PINO, adjoint, MAP Gauss–Newton &amp; ES-MDA with Laplace credible intervals &amp; SVD identifiability), ARD Matérn-5/2 GP, PCE, Co-Kriging, `Mop` surrogate tournament, ONNX NPU export, Bayesian optimization, CMA-ES, NSGA-II, FORM/SORM/Subset reliability, and POD/DMD/OpInf ROMs. |
| **Embodied AI, Robotics, PLC &amp; Digital Twins** | Clean-room **Featherstone 6D dynamics** (RNEA/CRBA/ABA) + analytical derivatives, LM &amp; differential IK, Khatib operational-space force/motion control, iLQR &amp; Hermite–Simpson direct collocation, **IEC 61131-3 PLC** virtual commissioning (ST/LD/SFC + live PLC view), AMR LiDAR localization &amp; vision inspection, URDF &amp; **MuJoCo MJCF** import, **`ctl_onnx`** neural policy blocks, Rayon-parallel **`pyomp.VecEnv`** (1–256 envs, zero-copy **DLPack** camera/LiDAR tensors), **60 Hz interactive real-time mode**, and **`omp-stream`** (WebSocket / MQTT + online EnKF/LETKF/UKF data assimilation). |
| **Open Standards, Embedded CAD &amp; Verification** | Embedded parametric B-rep CAD (`solidcraft` + `omp-cad` routing &amp; sim-ready prep + `pyomp.cad` + `fabkit` asset kits + optional OpenCASCADE STEP/IGES), bidirectional **OpenUSD (`.usdc`/`.usda` + `UsdPhysics`)**, **glTF 2.0 (`.glb`)**, offline WebGL2 HTML, pure-Rust **ParaView VTKHDF 2.1**, **FMI 2.0 &amp; 3.0** co-simulation (`omp-fmu`), **KiCad 7–9 &amp; IPC-2581** PCB import, **ASAM MDF4** DAQ import, sandboxed **WebAssembly (`wasmi`)** user code, and Ed25519 hash-signed **evidence packs (`omp-cli attest`)**. |
| **Physically Based 3D Path Tracing** | Built-in `wgpu` **Raster**, **Enhanced** (ray-traced shadows, AO &amp; reflections + à-trous denoiser), and **Path Traced / Offline** presets (compute BVH &amp; hardware ray queries) with legend-faithful field colormaps, **HUD compositor** overlays, CFD &amp; 3D magnetics volume ray-marching, water/glass refraction, CC0 HDRIs, 16-bit PNG &amp; 32-bit OpenEXR AOVs, GIF/MP4 export, and optional Intel OIDN. |

---

## Application Areas

OpenMultiPhysics ships with **773 ready-to-run examples** (**42 full-system**, 194 advanced, 399 intermediate, 138 simple) across **48 engineering topics**:

| Industry &amp; Application Area | Coupled Physics &amp; Capabilities | Built-In Examples |
|---|---|---|
| **EV Powertrains, 800 V SiC Drives &amp; Battery Safety** | 3D elastoplastic pole crush &rarr; internal short &rarr; 4-stage Arrhenius runaway &amp; venting; DFN P2D/SPMe Li-ion cells; multi-loop heat-pump thermal management in winter; 800 V SiC IPM drive + 2-stage gearbox NVH + solder/bondwire life; WLTC IPM rotor topology optimization | `ev_battery_pole_impact_crush`, `ev_battery_pack_runaway_propagation`, `sic_edrive_800v_nvh_life`, `ev_multiloop_thermal_wltp`, `topopt_ipm_motor_wltc`, `opt_ev_battery_cold_plate_pareto` |
| **AI Data Centers, PCB SI/PI &amp; 2.5D Chiplets** | Multi-rack 4&times;120 kW direct-to-chip liquid cooling pods with N+1 CDU failover &amp; heat reuse; JEDEC JESD51-14 2R / 7-port DELPHI thermal models; KiCad 7–9 &amp; IPC-2581 L0–L3 SI/PI/PDN/thermal/warpage with AC-adjoint decap optimization; TSV spreading &amp; CTE warpage | `ai_datacenter_liquid_cooling_pod`, `pcb_chiplet_2p5d_tsv_thermal_warpage`, `pcb_buck_hot_loop_thermal`, `topopt_coldplate_cht` |
| **Aerospace, eVTOL, Propulsion &amp; Aeroacoustics** | 3D GPU LBM rotor wakes + FW-H Formulation 1A tonal rotor noise; 3D LBM + Reissner shell wing aeroelasticity toward flutter; 3D VOF cryogenic propellant sloshing + PID TVC gimbal; Cantera finite-rate rocket nozzles | `quad_evtol_aero_acoustics_epnl`, `cfd_drone`, `aeroelastic_wing_flutter_vg`, `cryo_slosh_tvc_nozzle_3d`, `rocket_nozzle_gimbal_3d` |
| **Robotics, Autonomous Systems &amp; Embodied AI** | Humanoid 3-DOF FOC PMSM actuator &amp; bearing thermal co-design; autonomous wheel-loader 3D DEM/MPM excavation with LiDAR/Camera/IMU; hydroelastic thread contact; Euler–Eytelwein spatial tendons; ONNX policy control &amp; vectorized RL (`pyomp.VecEnv`) | `humanoid_leg_actuator_codesign`, `electric_wheel_loader_dig_cycle`, `mpm_bucket_mesh_excavation`, `vbd_cloth_drape_contact`, `robot_quadruped_onnx_policy` |
| **Manufacturing, Welding &amp; Virtual Commissioning** | IEC 61131-3 PLC (ST/LD/SFC) workcell automation; 6-axis robotic arc welding with moving Goldak volumetric heat source, weld element birth &amp; thermal vision; CNC turning/VMC chatter; AMR LiDAR factory navigation; WAAM/LPBF &amp; pellet extrusion | `mfg_virtual_welding_cell_flagship`, `mfg_plc_cobot_cnc_tending_cell`, `mfg_amr_factory_lidar_nav`, `mfg_waam_robot_cell_deposition`, `mfg_lpbf_metal_printer_multiphysics`, `mfg_cnc_vmc_spindle_chatter_thermal` |
| **Clean Energy, Grid SST/BESS &amp; Offshore Wind** | 15 MW floating offshore wind turbine (3D BEM, Chrono::FSI-TDPF waves, ANCF catenary moorings, RDO under wave uncertainty); Kaimal wind + LVRT grid fault + WEC bearing fatigue; 1 MW SiC SST + BESS hum/fault; R-290 &amp; 150 &deg;C steam heat pumps with PCM storage; PbLi MHD fusion blanket CHT | `fowt_15mw_bem_tdpf_moorings`, `wind_gearbox_grid_fault_wec`, `grid_sic_sst_bess_hum_fault`, `r290_monobloc_heat_pump_scop`, `industrial_steam_hp_pcm_tes`, `fusion_pbli_mhd_blanket_cht` |
| **Photonics (STOP), Full-Wave RF &amp; Generative Structures** | Coupled structural–thermal–optical performance (FE deformation &rarr; 3D ray tracing &rarr; Zernike wavefronts &rarr; FFT PSF/MTF &rarr; adjoint athermalization); full-wave RF antennas, cavities, waveguides, Floquet periodic arrays &amp; RCS (`FDTD/CPML`, `DGTD`, `FEM`, `MoM/PO`); 3D implicit gearbox, involute TVMS gears &amp; graded Gyroid TPMS lattices; PINO &amp; inverse BC/IC recovery | `lidar_telescope_stop_athermalization`, `opt_lidar_stop_athermal_adjoint`, `topopt_wave_inverse_design`, `topopt_implicit_gearbox_3d`, `internal_gear_contact`, `pino_heat_conduction_operator`, `inverse_heat_wall_flux` |
| **Biomedical Devices &amp; Soft Robotics** | Superelastic Nitinol stent crimp &amp; deployment hysteresis at two temperatures; hyperelastic pneumatic bending actuators; Pennes bioheat / CEM43 thermal dose; stirred bioreactors &amp; microfluidic DEP cell sorting | `nitinol_stent_pulsatile_fsi`, `pneumatic_soft_gripper_bending` |
| **Vibro-Acoustics, Audio &amp; Automotive NVH** | Hybrid FE–WBM acoustics, 1D thermoviscous duct TMM, Rayleigh fluid-loaded radiation, nonlinear large-signal loudspeakers, ISO 532-1 Zwicker loudness &amp; KEMAR binaural stereo audio synthesis; cross-plane V8 ECU &amp; dual exhaust; vehicle dynamics | `klippel_nonlinear_woofer_binaural`, `gas_engine_v8_ecu`, `nami_scooter` |

---

## Open V&amp;V Accuracy &amp; Performance Scorecard

Run `omp-cli scorecard --md` on any machine to execute the built-in **19-case multi-domain verification suite** against closed-form analytical solutions, conservation laws, and open standards (ASME, ISO, JEDEC, NAFEMS). Full benchmark tables and reproduction commands live in [`BENCHMARKS.md`](BENCHMARKS.md).

### Multi-Domain Scorecard Highlights (**19/19 meets criterion in 2.19 s** on 14-core / 36-GPU Apple M4 Max)

| Domain | Benchmark (`demo`) | Reference Solution / Open Standard | Relative Error | Wall Time | Status |
|---|---|---|---:|---:|---|
| **FEA / Solids** | CSG bracket static equilibrium (`csg_bracket`) | Exact resultant $\|\mathbf{R}\| = 2061.5528\text{ N}$ | **0.0000%** | 1.22 s | Meets criterion |
| **FEA / Beams** | Timoshenko cantilever deflection (`beams_static`) | Exact shear-flexible beam formula ($\kappa = 5/6$) | **0.0000%** | < 0.01 s | Meets criterion |
| **Modal** | Cantilever 1st bending mode (`cantilever_modal`) | Euler–Bernoulli eigenvalue ($\beta_1 = 1.875104$) | **0.0000%** | < 0.01 s | Meets criterion |
| **Multibody** | Underdamped harmonic period (`spring_mass_cases`) | Closed-form $T_d = 2\pi / (\omega_n\sqrt{1-\zeta^2})$ | **0.0023%** | 0.09 s | Meets criterion |
| **Electrical** | RC transient &amp; RLC AC resonance (`el_rc_step`, `el_rlc_ac`) | Exact exponential &amp; resonant impedance $\|Z(f_0)\| = R$ | **0.0002% / 0.0006%** | < 0.01 s | Meets criterion |
| **Magnetics** | M19 C-core saturation &amp; 3D Helmholtz (`mag_c_core_reluctance`, `mag_helmholtz_3d`) | Nonlinear Ampère's law &amp; Biot–Savart centerline $B_z(0)$ | **0.0000% / 0.0029%** | 0.01 / 0.53 s | Meets criterion |
| **Thermal / Electronics** | 3D FE conduction (`thermal`) &amp; JEDEC JESD51-14 2R (`th_delphi`) | 1D Fourier slab &amp; two-resistor junction temperature | **0.0000%** | 0.02 / < 0.01 s | Meets criterion |
| **Gas / WBM Acoustics** | Expansion muffler TL (`gas_muffler_tl`) &amp; pulsating sphere (`wbm_pulsating_sphere`) | Plane-wave TL &amp; monopole acoustic power (Pluymers 2006) | **0.0000%** | 0.03 s | Meets criterion |
| **Refrigeration / Chemistry** | Transcritical $\text{CO}_2$ (`ref_co2_heat_pump`) &amp; Cantera $\text{CH}_4$ PSR | First-law balance (90 bar) &amp; stoichiometric PSR equilibrium | **0.0000% / 0.0000%** | 0.08 / 0.18 s | Meets criterion |
| **Standards &amp; Post** | ASME Sec. VIII SCL · NAFEMS R0031 CLT · ISO 532-1 Loudness · Explicit Leapfrog · B-rep Inertia | Open ASME / NAFEMS / ISO 532-1:2017 (sone-scale definition, `4 sone`) / symplectic / signed-tetrahedron references | **0.0000%** (**0.0137%** ISO 532-1, **0.0004%** Leapfrog) | ≤ 0.02 s | Meets criterion |

### Verified GPU &amp; Robotics Solver Highlights (Apple M4 Max · 14-Core CPU / 36-Core GPU)

| Engine / Subsystem | Benchmark | Measured Accuracy | Wall Time |
|---|---|---|---|
| **GPU MLS-MPM (`omp-mpm`, Metal)** | Drucker–Prager granular sand slump (`mpm_granular_sand_slump`) | `mass_err = 8.38e-8`, CPU/GPU `com_diff = 4.85e-7 m` | **0.43 s** |
| **GPU VBD (`omp-vbd`, Metal)** | Nonlinear cloth drape over sphere (`vbd_cloth_drape_contact`) | Zero interpenetration, stable unilateral equilibrium | **1.26 s** |
| **Hydroelastic Contact** | ISO M20&times;3 nut-on-bolt thread rundown (`hydroelastic_nut_bolt_thread`) | **0.003%** axial load error, **1.6%** thread torque error | Fast CPU |
| **Spatial Tendon / Robotics** | Euler–Eytelwein capstan &amp; 2R IK tracking (`tendon_capstan_benchmark`, `robot_ik_pose_tracking`) | **< 0.01%** tension ratio, **9.94&times;10⁻⁹ m** TCP error | < 1 s |
| **Vectorized RL (`pyomp.VecEnv`)** | 8 parallel environments, in-place snapshot reset | **Bit-exact** across all **74 channels** (0 ULP drift) | Multi-core |

> **Verification &amp; Engineering Disclaimer:** OpenMultiPhysics is general-purpose engineering simulation software distributed under `MIT OR Apache-2.0`. Scorecard and benchmark outputs document numerical verification against analytical and published reference criteria ("meets criterion"). They do not constitute regulatory certification, product qualification, or a substitute for independent physical testing and Professional Engineer (PE) sign-off on safety-critical designs.

---

## Architecture Overview

```text
Desktop GUI (omp) · Headless CLI (omp-cli) · Python SDK (pyomp) · Web Portal (omp-web) · MCP Server (omp-mcp)
        │
        ▼
Model Map & Validation · Embedded B-Rep CAD (omp-cad / solidcraft) · Multi-Domain Co-Simulation Kernel (omp-core/src/)
   ├── Mechanics & FEA Bridge (C++ ABI) ──► Project Chrono (Core · FEA · Modal · Multicore · Vehicle · Peridynamics · FSI-TDPF)
   ├── Cross-Vendor GPU Solvers (CubeCL) ──► omp-lbm (CFD/VOF/MHD) · omp-mpm (Continuum) · omp-vbd (Soft Bodies/Cloth)
   ├── Pure-Rust Continuum & Systems     ──► Circuit/PCB/Echem · 0D/2D/3D Magnetics/MHD/Optics/RF · Thermal/Radiation/AM/Bioheat
   │                                         Hydraulics (MOC) · Real-Fluid Helmholtz EOS & Refrig · SPH · 2D FVM · WBM/1D Acoustics
   └── Gas & Chemical Kinetics (C ABI)   ──► Cantera v3.2 (Thermodynamics · Equilibrium · Kinetics · Transport · Flames)
        │
        ▼
Optimization, Adjoints, TopOpt, PINN/PINO, Inverse, UQ, ROM & Assimilation (opt/ · topopt/ · rom/ · assimilate/)
   └── Interchange & Outputs: VTKHDF 2.1 · OpenUSD (.usda + UsdPhysics) · glTF 2.0 · FMI 2.0/3.0 · Path-Traced PNG/EXR/GIF/MP4
```

---

## Documentation &amp; Physics Guides

Detailed physics documentation lives alongside each solver module in its subdirectory, while [`omp/README.md`](omp/README.md) serves as the core application manual (UI workflow, 3D rendering, FMI, WebAssembly plugins, DAQ import, `omp-cli attest`, AI assistant &amp; MCP, and validation index).

### Core Manuals &amp; Reference Tables

| Document | Contents |
|---|---|
| [`omp/README.md`](omp/README.md) | **Application User Manual**: Model Map, Geometry Editor, Studies, 3D Path-Traced Rendering, `post3d`, FMI 2.0/3.0, WebAssembly (`wasmi`), DAQ Import, Evidence Packs (`attest`), AI Assistant &amp; MCP (`omp-mcp`), Validation |
| [`BENCHMARKS.md`](BENCHMARKS.md) | **Open V&amp;V Scorecard &amp; GPU Benchmarks**: 19-case verification suite, Apple M4 Max GPU solver timings, and reproduction commands |
| [`BIBLIOGRAPHY.md`](BIBLIOGRAPHY.md) | **Comprehensive Literature &amp; Standards Bibliography**: Domain-by-domain table of peer-reviewed papers, textbooks, theses, and open standards mapped to every module and component |
| [`pyomp/README.md`](pyomp/README.md) | **Python SDK &amp; Vectorized RL (`pyomp`)**: `Model`, `Stepper`, Gymnasium `Env`, `VecEnv`, live camera/LiDAR DLPack tensors |
| [`web/README.md`](web/README.md) | **Web Portal (`omp-web`)**: Browser-based `egui`/WebGL2 front end for single-user `omp-server` |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | **Contribution Guidelines**: Quick developer CLI (`scripts/dev.py`), opt-in git hooks, DCO sign-off, clean-room citation standards, and per-module testing |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | **Repository Architecture & Contributor Map**: Workspace crates, simulation lifecycle, domain-to-test mapping, and scaffolding recipes |

### Subdirectory Physics Guides (`README_<physics>.md`)

| Physics Domain | Documentation | Protocols &amp; Standalone Crates |
|---|---|---|
| **Finite Elements, Composites, Fracture, Life &amp; TopOpt** | [`omp-core/src/fe/README_fea.md`](omp-core/src/fe/README_fea.md) | Beams/shells/solids, peridynamics, RBE2/3, CLT, ASME SCL, Johnson–Cook, Nitinol, 4-mode TopOpt, `pde/` |
| **Multibody, Contact, Vehicles, Drivetrain, Sensors &amp; Control** | [`omp/bridge/README_mechanics.md`](omp/bridge/README_mechanics.md) | Chrono::Multicore/Vehicle, bearings, hydroelastic threads, tendons, gears, valvetrain, `hydro_body`, `ctl_*`, `sens_*` |
| **GPU Material Point Method (MPM)** | [`mpm/README_mpm.md`](mpm/README_mpm.md) | [`mpm/PROTOCOL.md`](mpm/PROTOCOL.md) — Explicit/implicit MLS-MPM/APIC on Metal/Vulkan/DX12/CUDA |
| **GPU Vertex Block Descent (VBD)** | [`vbd/README_vbd.md`](vbd/README_vbd.md) | [`vbd/PROTOCOL.md`](vbd/PROTOCOL.md) — Graph-colored cloth, Neo-Hookean tet solids &amp; cables |
| **Robotics, Trajectory Optimization &amp; RL** | [`omp-core/src/robotics/README_robotics.md`](omp-core/src/robotics/README_robotics.md) | Featherstone RNEA/CRBA/ABA, IK/OSC, iLQR/collocation, URDF/MJCF, `ctl_onnx`, `pyomp.VecEnv` |
| **Electrical, Semiconductors, Drives, PCB &amp; Electrochemistry** | [`omp-core/src/circuit/README_electrical.md`](omp-core/src/circuit/README_electrical.md) | Pure-Rust MNA, EKV/BJT/logic, FOC drives, KiCad/IPC-2581 PCB SI/PI/chiplets, P2D batteries/fuel cells/DAC |
| **Magnetics (0D/2D/3D), MHD, STOP Optics &amp; RF** | [`omp-core/src/mag/README_magnetics.md`](omp-core/src/mag/README_magnetics.md) | Reluctance MMNA, 2D sliding-band FEM, 3D scalar &amp; $H(\mathrm{curl})$ FEM, Hartmann MHD, Zernike/MTF STOP, RF UPML |
| **Heat Transfer, Radiation, Electronics Thermal, AM &amp; Bioheat** | [`omp/README_thermal.md`](omp/README_thermal.md) | Lumped thermal networks, S2S radiation, PCM/moist air, JEDEC DELPHI, data centers, battery runaway, LPBF/induction, bioheat |
| **CFD (GPU LBM, SPH, 2D FVM, Droplets &amp; Flutter)** | [`omp-core/src/cfd/README_cfd.md`](omp-core/src/cfd/README_cfd.md) | [`lbm/PROTOCOL.md`](lbm/PROTOCOL.md) — Multi-GPU LBM/VOF/MHD, DFSPH/WCSPH, 2D FVM RANS/LES/boiling, flutter |
| **Gas Dynamics, Combustion, Engines &amp; Propulsion** | [`omp-core/src/gas/README_gas.md`](omp-core/src/gas/README_gas.md) | Shock-capturing 1D/2D/3D Euler, Cantera engines, turbo/PD compressors, RDEs, gimballed rocket nozzles |
| **Chemistry (Cantera Studies)** | [`omp-core/src/chem/README_chemistry.md`](omp-core/src/chem/README_chemistry.md) | Equilibrium, properties, transport, ignition delay, laminar flames, PSR/batch reactors, ROP &amp; sensitivity |
| **Refrigeration, Real-Fluid EOS &amp; Heat Pumps** | [`omp-core/src/refrig/README_refrigeration.md`](omp-core/src/refrig/README_refrigeration.md) | Pure-Rust Helmholtz EOS (13 pure + 4 GERG-2008 blends), AHRI 540 maps, frosting/defrost, EN 14825 SCOP |
| **Liquid Hydraulics &amp; Coolant Loops** | [`omp-core/src/hyd/README_hydraulics.md`](omp-core/src/hyd/README_hydraulics.md) | 18 `hyd_*` components, Newton steady flow, MOC water hammer, viscoelastic hoses, Rayleigh–Plesset cavitation |
| **Acoustics (WBM, 1D Ducts, Vibro-Acoustics &amp; Psychoacoustics)** | [`omp-core/src/wbm/README_acoustics.md`](omp-core/src/wbm/README_acoustics.md) | [`wbm/README.md`](wbm/README.md) — Hybrid FE–WB, thermoviscous TMM, Rayleigh radiation, ISO 532-1, EPNL, KEMAR audio |
| **Optimization, Surrogates, PINNs, Adjoints, UQ, ROM &amp; DA** | [`omp-core/src/opt/README_optimization.md`](omp-core/src/opt/README_optimization.md) | DOE, BO, CMA-ES, NSGA-II, L-BFGS-B, AD/adjoints, `MlpPinn`/GP/PCE/Co-Kriging, reliability, POD/DMD/OpInf, EnKF/UKF |

---

## Building from Source

OpenMultiPhysics builds natively on **macOS (Apple Silicon)**, **Linux (`x86_64`)**, and **Windows (`x86_64`)**, matching the CI recipes in [`.github/workflows/build.yml`](.github/workflows/build.yml). Self-contained release archives are also published on GitHub Releases for tagged `v*` and `rolling` builds.

### Common Prerequisites (All Platforms)

* **Rust (stable)** via [rustup](https://rustup.rs)
* **Git** (with submodules) and **CMake + Ninja**
* A **C++17** compiler

Clone the repository with submodules:

```bash
git clone --recursive https://github.com/OpenMultiPhysics/OpenMultiPhysics
cd OpenMultiPhysics
```

---

### macOS (Apple Silicon, `arm64`)

1. **Install system dependencies via Homebrew:**
   ```bash
   brew install cmake ninja eigen opencascade libomp hdf5
   export OMP_OCC_DIR="$(brew --prefix opencascade)/lib/cmake/opencascade"
   ```
   *(On Apple Silicon, sparse direct solves automatically use **Apple Accelerate** instead of Intel oneMKL, and GPU compute uses **Metal** out of the box. Note: installing `gmsh` via Homebrew may upgrade `opencascade` and `libomp`; if Project Chrono was previously built against older Homebrew versions of those libraries, run an incremental Chrono and bridge rebuild — `cmake --build build/chrono -j` followed by `cmake --build "$(scripts/bridge_dir.sh)" --config Release`.)*

2. **Fetch prebuilt Project Chrono &amp; Cantera (or build locally):**
   ```bash
   scripts/fetch_chrono.sh       # fast: prebuilt Chrono (Multicore, FSI-TDPF, double-precision Bullet)
   # or: scripts/build_chrono.sh # build bundled chrono/ submodule from source
   scripts/fetch_cantera.sh      # prebuilt Cantera v3.2 (or scripts/build_cantera.sh; needs `brew install boost`)
   ```

3. **Build OpenMultiPhysics and the unified GPU compute helper (`omp-gpu` serves LBM, MPM, and VBD from one binary):**
   ```bash
   cargo build --release -p omp --bins
   cargo build --release -p omp-gpu
   ```

---

### Linux (Ubuntu / Debian `x86_64`)

1. **Install build, GUI, Vulkan, and optional OpenCASCADE packages:**
   ```bash
   sudo apt-get update
   sudo apt-get install -y \
     cmake ninja-build lld libeigen3-dev patchelf pkg-config libtbb-dev \
     libocct-foundation-dev libocct-modeling-data-dev libocct-modeling-algorithms-dev \
     libocct-data-exchange-dev libfontconfig1-dev libfreetype-dev libfreeimage-dev \
     libxkbcommon-dev libwayland-dev libx11-dev libxcursor-dev libxi-dev libxrandr-dev \
     libgl1-mesa-dev mesa-vulkan-drivers vulkan-tools
   export RUSTFLAGS="-C link-arg=-fuse-ld=lld"
   export OMP_OCC_DIR="$(dirname "$(dpkg -L libocct-foundation-dev | grep -i 'OpenCASCADEConfig.cmake$' | head -1)")"
   ```

2. **Optional (recommended for large sparse FEA / required for release packages) — Intel oneMKL (`Chrono::PardisoMKL`):**
   Install `intel-oneapi-mkl-devel` from the Intel oneAPI apt repository and export:
   ```bash
   export MKLROOT=/opt/intel/oneapi/mkl/latest
   export CMAKE_PREFIX_PATH="$MKLROOT"
   export OMP_EXTRA_LIB_DIRS="$MKLROOT/lib:$MKLROOT/lib/intel64:/opt/intel/oneapi/compiler/latest/lib"
   ```
   *(Without oneMKL, sparse direct solves fall back cleanly to Eigen `SparseLU`.)*

3. **Fetch Chrono &amp; Cantera and build:**
   ```bash
   scripts/fetch_chrono.sh       # or scripts/build_chrono.sh
   scripts/fetch_cantera.sh      # or scripts/build_cantera.sh (needs libboost-dev)
   cargo build --release -p omp --bins
   cargo build --release -p omp-gpu    # unified GPU helper (LBM, MPM, VBD)
   ```

---

### Windows (`x86_64`, MSVC)

Run the following from a **Git Bash** shell initialized with the **x64 Native Tools Command Prompt for VS 2022** environment (note: ensure MSVC's `link.exe` precedes Git's `/usr/bin/link.exe` on `PATH`).

1. **Install Eigen3 (`vcpkg`), optional OpenCASCADE, and optional Intel oneMKL:**
   ```bash
   # Eigen3 via vcpkg
   "$VCPKG_INSTALLATION_ROOT/vcpkg" install eigen3 --triplet x64-windows
   export CMAKE_TOOLCHAIN_FILE="$(cygpath -m "$VCPKG_INSTALLATION_ROOT/scripts/buildsystems/vcpkg.cmake")"

   # Prebuilt OpenCASCADE (fast alternative to building OCCT from source)
   scripts/fetch_occt_windows.sh build/occt
   export OMP_OCC_DIR="$(cygpath -m "$PWD/build/occt/$(ls build/occt | grep opencascade- | head -1)/cmake")"

   # Optional: Intel oneMKL for Chrono::PardisoMKL (e.g., conda-forge `mkl-devel` or Intel oneAPI)
   # export MKLROOT="<path-to-mkl-Library>"
   # export CMAKE_PREFIX_PATH="$MKLROOT"
   ```

2. **Fetch Chrono &amp; Cantera and build:**
   ```bash
   scripts/fetch_chrono.sh       # or scripts/build_chrono.sh
   scripts/fetch_cantera.sh      # prebuilt Cantera v3.2 + HDF5 runtime
   cargo build --release -p omp --bins
   cargo build --release -p omp-gpu    # unified GPU helper (LBM, MPM, VBD)
   ```
   *(If building `omp-gpu` with optional CUDA enabled on Windows, build it with the dynamic CRT `/MD` via `RUSTFLAGS="-C target-feature=-crt-static"` to match `cubecl-cuda`'s LLVM libraries; see `.github/workflows/build.yml`.)*

---

### Quick Start, Profiles &amp; Tests

```bash
cargo run --release -p omp                                               # Launch desktop GUI
cargo run --release -p omp --bin omp-cli -- info --require-lbm           # Verify Chrono, Cantera & GPU helpers
cargo run --release -p omp --bin omp-cli -- cfd-devices                  # List Metal / Vulkan / DX12 / CUDA GPUs
cargo run --release -p omp --bin omp-cli -- scorecard --md               # Run 19-case Open V&V Scorecard (~2.2 s)
cargo run --release -p omp --bin omp-cli -- list --complexity flagship   # List 42 full-system multiphysics demos
cargo run --release -p omp --bin omp-cli -- run cfd_drone                # Run a coupled system demo headless
cargo run --release -p omp --bin omp-cli -- render cfd_drone --run --preset pt --out drone.png
cargo run --release -p omp --bin omp-cli -- mcp                          # Start MCP server on stdio (168 tools)
cargo run --release -p wbm --bin wbm                                     # Standalone WBM acoustics app
```

* **Development vs. Distribution profiles:** `--release` is tuned for fast incremental local iteration (`opt-level = 1` for workspace crates, `opt-level = 3` for dependencies and `wbm`/`omp-cad`). For maximum runtime speed, benchmarks, or portable archives, build with `--profile dist` (`opt-level = 3`, thin LTO, output in `target/dist`) and assemble self-contained packages with `scripts/package.sh`.
* **GPU self-tests:** `omp-gpu lbm --selftest`, `omp-gpu mpm --selftest`, and `omp-gpu vbd --selftest` (or standalone `omp-lbm`, `omp-mpm`, `omp-vbd`) validate kernels across all detected compute devices.
* **Per-module integration tests** (`omp/tests/<module>/main.rs` — 38 test modules, including `cross_solver` for public third-party solver comparison tests):
  ```bash
  cargo test --release -p omp --test thermal                               # One physics module
  cargo test --release -p omp --test mechanics -- frequency_response_sdof  # Single test
  OMP_SKIP_SLOW=1 cargo test --release -p omp                              # Full fast suite
  ```

### Developer Tooling

The repository includes a zero-dependency Python 3 developer CLI ([`scripts/dev.py`](scripts/dev.py)), opt-in client-side git hooks ([`.githooks/`](.githooks/README.md)), and a contributor architecture map ([`ARCHITECTURE.md`](ARCHITECTURE.md)) to speed up local iteration and catch registration or regression issues before pushing:

```bash
python3 scripts/dev.py doctor                 # Check toolchain, deps & Chrono/bridge staleness
python3 scripts/dev.py setup                  # Fetch prebuilt Chrono/Cantera & enable git hooks
python3 scripts/dev.py hooks install          # Enable opt-in DCO, commit-style & registration hooks
python3 scripts/dev.py impact                 # Map current git diff -> affected tests, scorecard & rebuilds
python3 scripts/dev.py build                  # Smart incremental build (bridge + omp + stale GPU helpers)
python3 scripts/dev.py check                  # Pre-PR check: static audit + affected tests + scorecard
python3 scripts/dev.py audit                  # Fast zero-compile checks (test/demo registration, DCO, hygiene)
python3 scripts/dev.py baseline save before   # Save .ompr solver baselines for affected or selected demos
python3 scripts/dev.py baseline diff before   # Compare current solver results against a saved baseline
python3 scripts/dev.py new test thermal my_check
python3 scripts/dev.py new demo my_example --topic "Heat transfer" --dim 0D
python3 scripts/dev.py new component th_my_block --domain thermal
```

* **Opt-in git hooks (`.githooks/`):** `commit-msg` verifies DCO sign-off (`git commit -s`) and Conventional Commits subjects; `pre-commit` catches unregistered tests/demos and force-staged ignored files (`OMP_SKIP_HOOKS=1` bypasses for one command; `OMP_HOOK_RUSTFMT=1` adds `rustfmt --check`).

---

## Contributing

Contributions from engineers, physicists, numerical analysts, and Rust/C++/GPU developers are welcome. Whether you are adding a new physics component, improving a GPU kernel, building a coupled system example, expanding analytical verification tests, or refining documentation:

* Read **[CONTRIBUTING.md](CONTRIBUTING.md)** and **[ARCHITECTURE.md](ARCHITECTURE.md)** for onboarding, the repo layout, and the unified developer CLI (`python3 scripts/dev.py doctor`, `impact`, `check`, `baseline`, `new`).
* **Dual-licensed contributions:** All contributions are accepted under `MIT OR Apache-2.0` (inbound = outbound per Apache-2.0 §5) and require a Developer Certificate of Origin sign-off (`git commit -s`).
* **Clean-room open literature:** Implement physics from governing equations in peer-reviewed papers, textbooks, theses, or public reports — never copy vendor manuals, proprietary handbooks, copyrighted standards tables, or non-permissive code. Cite every source in code comments and add it to [`BIBLIOGRAPHY.md`](BIBLIOGRAPHY.md).
* **Commit style:** Use Conventional Commits (`type(scope): summary`, e.g., `feat(mag): add 3D curl-curl preconditioner`) in the main repository; commits inside the `chrono/` submodule follow `chrono/AGENTS.md` so fixes can be submitted directly upstream to Project Chrono.

---

## License, Third-Party Notices &amp; Trademarks

OpenMultiPhysics (the first-party code of this repository: `omp/`, `lbm/`, `mpm/`, `vbd/`, `wbm/`, `cad/`, `omp-fmu/`, `pyomp/`, `web/`, `scripts/`) is dual-licensed under either of:

* the [Apache License, Version 2.0](LICENSE-APACHE), or
* the [MIT License](LICENSE-MIT),

at your option (SPDX: `MIT OR Apache-2.0`). Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this repository by you, as defined in the Apache-2.0 license, shall be dual-licensed as above, without any additional terms or conditions.

The libraries it builds on retain their own permissive or dynamically linked licenses — see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and [`licenses/`](licenses/):

| Component | License |
|---|---|
| Project Chrono, Cantera, SUNDIALS | BSD 3-Clause |
| Rust crates (`omp`, `lbm` / `mpm` / `vbd` / CubeCL, `wbm`, `egui`, `faer`, etc.), `yaml-cpp`, `fmt` | Mostly MIT / Apache-2.0 |
| `wasmi` WebAssembly interpreter (`wasmparser` / `wat`) | MIT or Apache-2.0 (with LLVM exception for `wasmparser`/`wat`) |
| Eigen (`EIGEN_MPL2_ONLY`), Spectra, `smartstring`, `buildid` | MPL 2.0 (file-level copyleft, unmodified) |
| GCC runtime libraries (`libstdc++`, `libgcc_s`, `libgomp`, `libgfortran`, `libatomic`; Linux packages) | GPL 3 with GCC Runtime Library Exception 3.1 (`licenses/gcc-runtime/`) |
| Open CASCADE (CAD import), FFmpeg (`lib/ffmpeg`, MP4 export without GPL/nonfree parts) | LGPL 2.1 / 3, replaceable shared library or separate program (`SOURCE.txt`) |
| Intel oneMKL (Linux / Windows packages) | Intel Simplified Software License (binary redistribution) |
| Intel Open Image Denoise (optional opt-in download via `omp-cli oidn-install`) | Apache-2.0 |
| `obvhs` (path-tracer BVH), `exr` (OpenEXR) | `obvhs`: MIT OR Apache-2.0; `exr`: BSD 3-Clause |
| Embedded CAD engine (`solidcraft/`, "based on SolidCraft"), `cadmpeg` readers | SolidCraft: MIT OR Apache-2.0; `solidcore` &amp; `cadmpeg`: Apache-2.0; embedded fonts: SIL OFL 1.1 |
| Four 1k HDR environment maps (Poly Haven, `assets/hdri/`) | CC0 1.0 Universal (public domain) |

Submodules not covered by the root license: `chrono/`, `cantera/`, and `solidcraft/` carry their own license files (`solidcraft/LICENSE-BRAND` reserves the SolidCraft name and artwork; copies in [`licenses/solidcraft/`](licenses/solidcraft) and [`licenses/solidcore/`](licenses/solidcore)). `scripts/package.sh` bundles `LICENSE-MIT`, `LICENSE-APACHE`, `NOTICE`, `THIRD_PARTY_NOTICES.md`, `licenses/`, and a crate/library inventory into every archive, `pyomp` wheel, exported FMU, and `omp-web` build, and halts if any GPL library would be shipped (also viewable in-app via **? &rarr; Licenses and acknowledgements** or `omp-cli licenses`).

**Trademarks:** The names "OpenMultiPhysics" and "OMP" and the logo are covered by [`TRADEMARKS.md`](TRADEMARKS.md). Third-party product, standard, vehicle, and company names (SolidCraft, NVIDIA, Omniverse, CUDA, OpenUSD, Khronos, glTF, Houdini, NI, LabVIEW, TDMS, ASAM, MDF, Tektronix, Keysight, Rigol, ParaView, Blender, KiCad, MuJoCo, Anthropic, Claude, OpenAI, Codex, Cursor, Google, Antigravity, Kubernetes, Slurm, Modelica, and vehicle names in Chrono's vehicle data) are trademarks of their respective owners, used for identification only. OpenMultiPhysics is not affiliated with, sponsored by, or endorsed by them.

## References

All peer-reviewed papers, textbooks, theses, technical reports, and open engineering standards used across OpenMultiPhysics — mapped to the exact modules and components where they are implemented — are cataloged in **[`BIBLIOGRAPHY.md`](BIBLIOGRAPHY.md)**.
