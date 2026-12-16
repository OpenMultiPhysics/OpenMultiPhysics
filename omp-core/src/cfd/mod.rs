//! Computational fluid dynamics with `omp-lbm` (Rust + CubeCL lattice Boltzmann engine on GPU/CPU
//! compute devices): CFD Fluid Domains (2D D2Q9 or 3D D3Q19 / D3Q27 lattices, far-field / periodic / wall
//! faces, optional temperature field with Boussinesq buoyancy, VOF free surface, transported and reacting
//! species) with immersed bodies, propellers, gas inlets, liquid regions, Lagrangian particles and probes,
//! co-simulated with Chrono bodies and shafts, the gas network and the lumped thermal network, with
//! rotor-noise estimates for the acoustics tools.
//!
//! The LBM solver runs as a separate helper process (`omp-lbm`, protocol in `lbm/PROTOCOL.md`).

pub mod acoustic;
pub mod coupling;
pub mod defs;
pub mod docs;
pub mod fsi;
pub mod fwh;
pub mod geom;
pub mod helper;
pub mod link;
pub mod params;
pub mod pd_flutter;
pub mod post;
pub mod react;
pub mod scene;
pub mod spray;
pub mod viz;
pub mod vof_fe;

pub use defs::{defs, is_cfd, notes};
pub use docs::{channel_notes, specific_help};

/// Unified model validation hook for the CFD domain.
pub fn validate(p: &crate::model::Project, issues: &mut Vec<crate::issue::Issue>) {
    link::validate(p, issues);
}
