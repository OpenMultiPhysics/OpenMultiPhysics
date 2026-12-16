//! 2D Darcy–Brinkman fluid flow and Conjugate Heat Transfer (CHT) topology optimization solver
//! with exact coupled discrete adjoints, supporting both Mode C continuum MMA/GCMMA optimization
//! and Mode A/B implicit channel SDF evaluation via [`TopOptPhysics`].
//!
//! # Discretization
//!
//! Uses a Marker-and-Cell (MAC) staggered finite-volume grid `(nx, ny)` over `[0, Lx] × [0, Ly]`
//! (with out-of-plane channel depth `depth_m` [m]):
//! * Cell pressures `p_{i,j}`, temperatures `T_{i,j}`, and physical densities `\bar{\rho}_{i,j}`
//!   live at cell centers `((i + 0.5) Δx, (j + 0.5) Δy)`.
//! * Horizontal velocities `u_{i,j}` live on vertical faces `(i Δx, (j + 0.5) Δy)` (`0 <= i <= nx`).
//! * Vertical velocities `v_{i,j}` live on horizontal faces `((i + 0.5) Δx, j Δy)` (`0 <= j <= ny`).
//!
//! This layout guarantees exact inf-sup stability without checkerboard pressure modes, cell-wise
//! discrete divergence-free continuity `\nabla \cdot \mathbf{u} = 0`, and global mass and energy
//! conservation to machine precision.
//!
//! # References
//!
//! * T. Borrvall, J. Petersson, "Topology optimization of fluids in Stokes flow",
//!   *Int. J. Numer. Meth. Fluids* 41(1):77–107, 2003.
//! * J. Alexandersen, N. Aage, C. S. Andreasen, O. Sigmund, "Topology optimisation for natural
//!   convection problems", *Int. J. Numer. Meth. Fluids* 76(10):699–721, 2014.
//! * F. H. Harlow, J. E. Welch, "Numerical calculation of time-dependent viscous incompressible flow
//!   of fluid with free surface", *Phys. Fluids* 8(12):2182–2189, 1965.
//! * S. V. Patankar, *Numerical Heat Transfer and Fluid Flow*, Hemisphere, 1980 (§4.2.3).
//! * K. Svanberg, "The method of moving asymptotes—a new method for structural optimization",
//!   *Int. J. Numer. Meth. Eng.* 24(2):359–373, 1987.
//! * F. Wang, B. S. Lazarov, O. Sigmund, "On projection methods, convergence and robust
//!   formulations in topology optimization", *Struct. Multidisc. Optim.* 43(6):767–784, 2011.
//! * G. Kreisselmeier, R. Steinhauser, "Systematic control design by optimizing a vector
//!   performance index", *IFAC Symp. Computer Aided Design of Control Systems*, 1979.

mod adjoint_2d;
mod adjoint_3d;
mod flow_2d;
mod flow_3d;
mod implicit;
mod types;

#[cfg(test)]
mod tests;

pub use adjoint_2d::{eval_fluid_cht, eval_fluid_cht_all_sensitivities, solve_fluid_cht_topopt};
pub use adjoint_3d::{eval_fluid_cht_3d, eval_fluid_cht_all_sensitivities_3d, solve_fluid_cht_topopt_3d};
pub use flow_3d::{
    FluidChtEval3D, FluidChtFilter3D, FluidChtProblem3D, FluidChtResult3D, FluidChtSolverBackend3D,
    FluidChtSolverCache3D,
};
pub use implicit::{ChannelParametrization, ImplicitChannelChtPhysics};
pub use types::{
    FlowBoundaryBc, FluidChtEval, FluidChtObjective, FluidChtProblem, FluidChtResult, FluidChtSolverCache,
    FluidChtSolverOptions, FluidChtTopOptConfig, ThermalBoundaryBc, ThermalConductivityLaw,
};
