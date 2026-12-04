//! Computational fluid dynamics with [FluidX3D](https://github.com/ProjectPhysX/FluidX3D) (lattice Boltzmann
//! method on OpenCL devices): CFD Fluid Domains (2D D2Q9 or 3D D3Q19 lattices, far-field / periodic / wall
//! faces, optional temperature field with Boussinesq buoyancy, transported and reacting species) with immersed
//! bodies, propellers, gas inlets and probes, co-simulated with Chrono bodies and shafts, the gas network and the
//! lumped thermal network, with rotor-noise estimates for the acoustics tools.
//!
//! FluidX3D runs in a helper process (`omp-fluidx3d-*`, built from the `fluidx3d` submodule by
//! `scripts/build_fluidx3d.sh`; protocol in `omp/cfd/PROTOCOL.md`).

pub mod acoustic;
pub mod coupling;
pub mod defs;
pub mod fsi;
pub mod geom;
pub mod helper;
pub mod link;
pub mod react;
pub mod scene;
pub mod viz;

pub use defs::{defs, is_cfd, notes};
