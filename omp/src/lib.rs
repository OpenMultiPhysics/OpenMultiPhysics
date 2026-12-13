//! OpenMultiPhysics: a system builder and post-processor for multibody / multiphysics
//! models on top of Project Chrono (Chrono::Core, Chrono::Modal, Chrono::Vehicle), with
//! wave based method acoustics as an additional analysis.
//!
//! * [`model`] — project data: components on a 2D model map, connections, run and case setup
//! * [`library`] — the component templates (0D/1D/2D/3D × category) and the Chrono classes they map to
//! * [`fe`] — finite element parts: geometry, meshing, connection areas
//! * [`assemble`] — turns the model map into a Chrono system through the C++ bridge
//! * [`validate`] — model rules checked while editing and before running
//! * [`run`] — transient / static / modal studies, additional analyses and result collection
//! * [`vehicle`] — Chrono::Vehicle components
//! * [`bearing`] — rolling-element (Hertz) and journal (Reynolds / Ocvirk) bearings as body-body force laws
//! * [`circuit`] — electrical circuits, power electronics and electric drives (`el_*` components)
//! * [`wbm_link`] — WBM acoustics as an additional analysis
//! * [`gas`] — gas dynamics, combustion and engines (`gas_*` components, Cantera)
//! * [`cfd`] — computational fluid dynamics (`cfd_*` components, `omp-lbm` lattice Boltzmann helper process)
//! * [`sph`] — Lagrangian Smoothed Particle Hydrodynamics (`sph_*` components, pure-Rust DFSPH & δ-WCSPH)
//! * [`refrig`] — refrigeration and heat pump cycles with real refrigerants (`ref_*` components, Cantera pure fluids)
//! * [`chem`] — chemistry, mixture thermodynamics and transport studies (`chem_*` components, Cantera)
//! * [`audio`] — audio clips (WAV) from the acoustic results of a run
//! * [`demos`] — example models (one file each)
//! * [`mcp`] — AI assistant: tool layer, MCP server (`omp-mcp`), LLM client
//! * [`chrono`] — safe wrapper over the `omp_chrono` C bridge
//! * [`units`] — unit families and display conversions (attribute inputs, plot axes), dimensions and compound unit text
//! * [`valvetrain`] — cam and valvetrain dynamics (`vt_*` components: cams, followers, pushrods, rockers, desmodromic and hydraulic actuation, springs, valves)
//! * [`subassembly`] — named groups of components with exposed ports and parameters, instanced and flattened before a run
//! * [`pde`] — continuum PDE toolkit: sparse CSR algebra, Krylov solvers (CG, GMRES, BiCGStab, MINRES), ILU(k) and smoothed-aggregation AMG
//! * [`post3d`] — non-conformal field mapping (supermesh / RBF), 3D field calculator, Q / λ2 vortex cores, probes, case diff
//! * [`acoustics1d`] — 1D duct acoustics (transfer-matrix mufflers) and Rayleigh-integral radiation of baffled surfaces
//! * [`cosim`], [`fmu_import`], [`fmu_export`] — FMI 2/3 co-simulation: imported FMUs in the signal graph, models exported as FMUs
//! * [`daq`], [`report`], [`studies`] — measurement data readers for calibration, auto-refresh report templates, PM machine efficiency maps and drive cycles
//! * [`life`] — fatigue and durability: damage accumulation, rainflow counting, reliability audit of run results
//! * [`fluids`] — pure-Rust real-fluid properties (Helmholtz equations of state with CoolProp coefficients) for refrigerant components
//! * [`pcm`], [`psychro`] — phase-change materials and psychrometrics (humid air, frost)
//! * [`hyd`] — liquid networks and hydraulics (`hyd_*` components: pumps, valves, pipes with water hammer, cylinders, heat exchangers)
//! * [`radiation`] — gray-diffuse surface-to-surface radiation enclosures (view factors, radiosity network) for the heat network
//! * [`expr`] — expressions of case parameters with units and dimension checks (attribute values)
//! * [`usercode`] — sandboxed user code (WebAssembly modules, native plugins) for control blocks, material laws and correlations
//! * [`stream`] — live streaming of running models (WebSocket, MQTT) for hardware-in-the-loop and digital twins (`omp-stream`)
//! * [`rom`] — model-order reduction: snapshots, POD, DMD, operator inference, parametric field ROMs, C99 / ONNX / `ctl_rom` export
//! * [`assimilate`] — data assimilation: Kalman, EnKF / ETKF (inflation, localization), UKF behind the `Filter` trait
//! * [`cloud`] — `omp-worker` / `omp-server` HTTP platform: remote case execution, cluster launchers, web portal
//! * [`attest`] — signed evidence packs (model, results, check-set reports, manifest hashes, Ed25519 signature)
//! * [`pkg`] — package registry client for models, subassemblies and material libraries

// the MCP tool schemas are large json! literals
#![recursion_limit = "256"]

/// Version of the application and the packages: the release tag (`0.5.0`), or `0.5.0-rolling` between releases.
/// Set by `build.rs` from the git tags, see [`omp_version`](build) there.
pub const VERSION: &str = env!("OMP_VERSION");

/// 1D duct acoustics (transfer-matrix mufflers, LNS thermoviscous losses) and Rayleigh-integral radiation of baffled surfaces.
pub mod acoustics1d;
pub mod am;
pub mod apps;
pub mod assemble;
pub mod assimilate;
pub mod attest;
pub mod audio;
pub mod audit;
pub mod bearing;
pub mod biomed;
pub mod cfd;
pub mod chem;
pub mod chrono;
pub mod circuit;
pub mod cloud;
pub mod colormap;
pub mod comp;
pub mod control;
pub mod control_blocks;
pub mod cosim;
pub mod daq;
pub mod delphi_dc;
pub mod demos;
pub mod diff;
pub mod docs;
pub mod drivetrain;
pub mod electrochem;
pub mod export;
pub mod expr;
pub mod fe;
pub mod fluids;
pub mod fmu_export;
pub mod fmu_import;
pub mod gears;
pub mod geom;
pub mod geom2d;
pub mod gltf_export;
pub mod gas;
pub mod hash;
pub mod hdf5;
pub mod html3d;
pub mod hyd;
pub mod hydro;
pub mod hydroelastic;
pub mod impact;
pub mod layout_flow;
pub mod library;
pub mod life;
pub mod mag;
pub mod materials;
pub mod mcp;
pub mod mechviz;
pub mod mhd;
pub mod migrate;
pub mod model;
pub mod mpm;
pub mod opt;
pub mod optics;
pub mod pcb;
pub mod pcm;
pub mod pde;
pub mod pkg;
pub mod platform;
pub mod plc;
pub mod post3d;
pub mod post;
pub mod psychoacoustics;
pub mod psychro;
pub mod radiation;
pub mod realtime;
pub mod recorder;
pub mod refrig;
pub mod robotics;
#[cfg(not(target_arch = "wasm32"))]
pub mod render;
pub mod report;
pub mod rom;
pub mod run;
pub mod scope;
pub mod scorecard;
pub mod sensors;
pub mod soft;
pub mod sph;
pub mod stream;
pub mod studies;
pub mod subassembly;
pub mod tendon;
pub mod thermal_net;
pub mod thermviz;
pub mod topopt;
pub mod turbo;
pub mod units;
pub mod usd_crate;
pub mod usd_export;
pub mod usd_import;
pub mod usercode;
pub mod validate;
pub mod valvetrain;
pub mod vbd;
pub mod vehicle;
pub mod versions;
/// WBM acoustics as an additional analysis (`wbm/link.rs`).
#[path = "wbm/link.rs"]
pub mod wbm_link;
