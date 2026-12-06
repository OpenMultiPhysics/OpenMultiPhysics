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
//! * [`circuit`] — electrical circuits, power electronics and electric drives (`el_*` components)
//! * [`wbm_link`] — WBM acoustics as an additional analysis
//! * [`gas`] — gas dynamics, combustion and engines (`gas_*` components, Cantera)
//! * [`cfd`] — computational fluid dynamics (`cfd_*` components, `omp-lbm` lattice Boltzmann helper process)
//! * [`refrig`] — refrigeration and heat pump cycles with real refrigerants (`ref_*` components, Cantera pure fluids)
//! * [`chem`] — chemistry, mixture thermodynamics and transport studies (`chem_*` components, Cantera)
//! * [`audio`] — audio clips (WAV) from the acoustic results of a run
//! * [`demos`] — example models (one file each)
//! * [`mcp`] — AI assistant: tool layer, MCP server (`omp-mcp`), LLM client
//! * [`chrono`] — safe wrapper over the `omp_chrono` C bridge
//! * [`units`] — unit families and display conversions (attribute inputs, plot axes), dimensions and compound unit text
//! * [`valvetrain`] — cam and valvetrain dynamics (`vt_*` components: cams, followers, pushrods, rockers, desmodromic and hydraulic actuation, springs, valves)
//! * [`subassembly`] — named groups of components with exposed ports and parameters, instanced and flattened before a run
//! * [`expr`] — expressions of case parameters with units and dimension checks (attribute values)

/// Version of the application and the packages: the release tag (`0.4.1`), or `0.4.1-rolling` between releases.
/// Set by `build.rs` from the git tags, see [`omp_version`](build) there.
pub const VERSION: &str = env!("OMP_VERSION");

pub mod assemble;
pub mod audio;
pub mod cfd;
pub mod chem;
pub mod chrono;
pub mod circuit;
pub mod control;
pub mod demos;
pub mod docs;
pub mod export;
pub mod expr;
pub mod fe;
pub mod geom;
pub mod geom2d;
pub mod gas;
pub mod hdf5;
pub mod library;
pub mod mag;
pub mod mcp;
pub mod mechviz;
pub mod migrate;
pub mod model;
pub mod opt;
pub mod platform;
pub mod realtime;
pub mod refrig;
pub mod run;
pub mod scope;
pub mod subassembly;
pub mod thermal_net;
pub mod thermviz;
pub mod units;
pub mod validate;
pub mod valvetrain;
pub mod vehicle;
pub mod versions;
/// WBM acoustics as an additional analysis (`wbm/link.rs`).
#[path = "wbm/link.rs"]
pub mod wbm_link;
