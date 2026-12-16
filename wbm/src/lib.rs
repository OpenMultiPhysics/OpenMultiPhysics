//! Wave based method (WBM) for steady-state acoustics in 2D and 3D.
//!
//! Implementation of the wave based method as described in B. Pluymers, *Wave based
//! modelling methods for steady-state vibro-acoustics*, PhD thesis, KU Leuven, 2006:
//! convex subdomain partitioning, Cartesian wave function sets for bounded subdomains,
//! the frequency dependent truncation rule, Galerkin weighted residual formulation of the
//! boundary conditions, impedance (Robin) coupling between subdomains and outgoing
//! wave function expansions for unbounded problems.

pub mod analytic;
pub mod build2d;
pub mod build3d;
pub mod examples;
pub mod fe;
pub mod geom;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod meshgen;
pub mod model;
pub mod render;
pub mod solver;
pub mod sparse;
pub mod special;
pub mod wavefun;

pub use num_complex::Complex64 as C64;
