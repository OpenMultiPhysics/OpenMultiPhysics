//! Unstructured cell-centred finite-volume solver for incompressible flow (pure Rust).
//!
//! * [`mesh`]: polyhedral / polygonal meshes in 2D and 3D (owner / neighbour face addressing,
//!   periodic patch pairs, over-relaxed non-orthogonal decomposition, least-squares weights, wall
//!   distance) and structured / triangle / tetrahedron generators.
//! * [`linalg`]: LDU matrices on the face addressing, DIC / DILU-preconditioned CG and BiCGStab with
//!   residuals normalised by the mean-value scale (Jasak 1996), and the [`linalg::LinearSolver`] swap point.
//! * [`direct`]: adapters to the shared `pde` solvers (`faer` sparse direct, CG / BiCGStab + AMG).
//! * [`ops`]: boundary values, Gauss / least-squares gradients, skew-corrected interpolation,
//!   generic transport assembly (upwind, linear upwind, central, bounded central by deferred
//!   correction; over-relaxed non-orthogonal diffusion), Euler / BDF2 time terms, relaxation.
//! * [`sst`]: Menter k-ω SST (2003) constants, blending functions and eddy viscosity.
//! * [`turb`]: GEKO, the SSG/LRR-ω Reynolds-stress model, the one-equation γ transition model and DDES
//!   shielding hybrid RANS–LES (WALE / Smagorinsky subgrid): closures and transport solvers.
//! * [`solver`]: SIMPLE / SIMPLEC (steady) and PISO / PIMPLE (transient) with Rhie–Chow
//!   interpolation, laminar or k-ω SST with automatic wall treatment or low-Re integration to the
//!   wall, passive or Boussinesq energy equation with a volumetric heat source and coupled
//!   discrete-ordinates radiation; velocity inlet, pressure outlet, no-slip / moving
//!   wall, symmetry and periodic boundaries.
//! * [`cases`]: built-in 2D geometries (channel, lid-driven cavity, backward-facing step), inlet
//!   profiles and reference data of the verification cases.
//! * [`model`]: the `fvm_flow_2d` model component.
//! * [`multiphase`], [`wall_boiling`], [`cavitation`]: Eulerian two-fluid flow, RPI wall boiling,
//!   cavitation mass transfer; [`vof_two_phase`]: sharp-interface 2D VOF with balanced-force CSF;
//!   [`radiation_do`]: discrete-ordinates radiation; [`adjoint`]: discrete
//!   adjoint shape sensitivities; [`morph`]: RBF mesh morphing.

pub mod adjoint;
pub mod cases;
pub mod cavitation;
pub mod direct;
pub mod linalg;
pub mod mesh;
pub mod model;
pub mod morph;
pub mod multiphase;
pub mod ops;
pub mod params;
pub mod radiation_do;
pub mod shape_adjoint;
pub mod solver;
pub mod sst;
pub mod turb;
pub mod twofluid_model;
pub mod vof_two_phase;
pub mod wall_boiling;
pub mod wired;

pub use cavitation::CavitationSettings;
pub use mesh::{Mesh, MeshBuilder, V3};
pub use solver::{
    Algorithm, FlowSolver, HeatSource, Init, PassiveScalarSettings, PatchBc, Radiation, Residuals, Settings, Thermal,
    Turbulence, WallTreatment,
};
pub use turb::{GekoCoeffs, Hybrid, Sgs, Transition, TurbOptions};
pub use vof_two_phase::{TwoPhaseVofConfig, TwoPhaseVofSolver, TwoPhaseVofStepResult, VofWallBc};
