//! Core physics solvers, model graph, CAD, and C++ bridge for OpenMultiPhysics (`omp-core`).
//!
//! Kept free of `omp-demos`, `omp-render` (`wgpu`), and GUI dependencies so `omp-fmu` and
//! incremental builds compile only the solver kernel.

#![recursion_limit = "256"]

/// Version of the application and the packages.
pub const VERSION: &str = env!("OMP_VERSION");

pub mod acoustics;
pub mod acoustics1d;
pub mod aero;
pub mod am;
pub mod apps;
pub mod assemble;
pub mod assimilate;
pub mod attest;
pub mod audit;
pub mod bearing;
pub mod biomed;
pub mod builder;
pub mod cfd;
pub mod chem;
pub mod chrono;
pub mod circuit;
pub mod cloud;
pub mod colormap;
pub mod comp;
pub mod comp_def;
pub mod comp_types;
pub mod control;
pub mod cosim;
pub mod cosim_energy;
pub mod coupling_lint;
pub mod daq;
pub mod demo_registry;
pub mod diff;
pub mod docs;
pub mod domain_registry;
pub mod domain_runtime;
pub mod drivetrain;
pub mod electrochem;
pub mod exec;
pub mod expr;
pub mod fe;
pub mod fluids;
pub mod fmu_export;
pub mod fmu_import;
pub mod gas;
pub mod gears;
pub mod geom;
pub mod geom2d;
pub mod hash;
pub mod html3d;
pub mod hyd;
pub mod hydro;
pub mod hydroelastic;
pub mod impact;
pub mod io;
pub mod issue;
pub mod layout_flow;
pub mod library;
pub mod life;
pub mod mag;
pub mod materials;
pub mod math;
pub mod mechviz;
pub mod mhd;
pub mod migrate;
pub mod model;
pub mod mpm;
pub mod opt;
pub mod optics;
pub mod params;
pub mod pcb;
pub mod pde;
pub mod pkg;
pub mod platform;
pub mod plc;
pub mod post;
pub mod post3d;
pub mod preflight;
pub mod psd;
pub mod realtime;
pub mod recorder;
pub mod refrig;
pub mod report;
pub mod result;
pub mod result_store;
pub mod robotics;
pub mod rom;
pub mod rotordyn;
pub mod run;
pub mod scene;
pub mod scope;
pub mod scorecard;
pub mod scripts;
pub mod sensors;
pub mod soft;
pub mod sph;
pub mod stream;
pub mod studies;
pub mod subassembly;
pub mod telemetry;
pub mod tendon;
pub mod thermal;
pub mod thermviz;
pub mod topopt;
pub mod turbo;
pub mod typed_params;
pub mod units;
pub mod usercode;
pub mod validate;
pub mod valvetrain;
pub mod vbd;
pub mod vehicle;
pub mod versions;
#[path = "wbm/link.rs"]
pub mod wbm_link;
pub mod zipio;

// Backward-compatible root aliases for domain modules moved into subfolders.
pub use acoustics::{audio, psychoacoustics};
pub use control::blocks as control_blocks;
pub use io::{export, gltf_export, hdf5, usd_crate, usd_import};
pub use realtime::async_rt as realtime_async;
pub use thermal::net as thermal_net;
pub use thermal::{delphi_dc, pcm, psychro, radiation};
