//! Additive manufacturing and induction surface heat-treatment physics cores.
//!
//! * [`induction_quench`] — moving-coil electromagnetic induction heating with Curie-temperature
//!   permeability drop $\mu_r(T)$, temperature-dependent skin depth $\delta(T)$, 1D/2D radial-axial
//!   transient heat conduction, spray-quench convective/radiative CHT, austenitization,
//!   Koistinen–Marburger martensite kinetics, hardened case depth, and Rockwell HRC hardness.
//! * [`lpbf_inherent_strain`] — layer-by-layer element-birth inherent-strain thermomechanical
//!   FEM solver (2D Q4/Q8 and 3D Hex8 via `faer`), sacrificial support-release springback,
//!   residual stress recovery, and iterative geometric pre-distortion compensation.
//!
//! All quantities use SI units (m, s, K, Pa, W, A/m, T, S/m).

pub mod induction_quench;
pub mod lpbf_inherent_strain;

pub use induction_quench::{
    CurieMaterial, InductionQuenchConfig, InductionQuenchResult, InductionQuenchSolver,
    koistinen_marburger, skin_depth,
};
pub use lpbf_inherent_strain::{
    CompensationStep, InherentStrain, Lpbf2dResult, Lpbf2dSolver, Lpbf3dMesh, Lpbf3dResult,
    Lpbf3dSolver, LpbfMaterial,
};
