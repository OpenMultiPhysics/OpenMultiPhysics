//! Pure-Rust multi-core Smoothed Particle Hydrodynamics (SPH) fluid analysis and two-way rigid-body FSI.
//!
//! All formulations follow open peer-reviewed literature:
//! - Wendland C2 (Dehnen & Aly 2012) and Cubic Spline M4 (Monaghan 1992) smoothing kernels.
//! - Divergence-Free SPH / DFSPH (Bender & Koschier 2015, 2017) and delta-WCSPH with Tait EOS
//!   and density diffusion (Molteni & Colagrossi 2009; Antuono et al. 2010).
//! - Boundary handling and two-way rigid-body coupling (Akinci et al. 2012; Adami et al. 2012).
//! - Laminar viscosity (Morris et al. 1997; Cleary 1998), Carreau-Yasuda non-Newtonian rheology,
//!   and heat conduction (Cleary & Monaghan 1999).
//! - Continuum Surface Force (CSF) surface tension with renormalized curvature (Brackbill et al. 1992; Bonet & Lok 1999) and wall wetting adhesion (Akinci et al. 2013).

pub mod defs;
pub mod gpu;
pub mod grid;
pub mod kernel;
pub mod link;
pub mod solver;

pub use defs::{channel_notes, defs, is_sph, notes, specific_help};
pub use link::{SphRt, validate};
