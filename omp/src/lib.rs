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
//! * [`wbm_link`] — WBM acoustics as an additional analysis
//! * [`demos`] — example models (one file each)
//! * [`chrono`] — safe wrapper over the `omp_chrono` C bridge

pub mod assemble;
pub mod chrono;
pub mod demos;
pub mod docs;
pub mod fe;
pub mod library;
pub mod migrate;
pub mod model;
pub mod run;
pub mod validate;
pub mod vehicle;
/// WBM acoustics as an additional analysis (`wbm/link.rs`).
#[path = "wbm/link.rs"]
pub mod wbm_link;
