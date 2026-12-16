//! Continuum PDE toolkit: sparse linear algebra backbone, finite-element / finite-volume spaces and assemblers.
//!
//! Linear solver backbone (real `f64` and complex [`C64`] systems, 1e5–1e6 unknowns):
//! * [`sparse`]: CSR matrix ([`CsrMatrix`]) with rayon-parallel SpMV / SpGEMM, triplet assembly, Dirichlet
//!   elimination, conversions to / from `faer` 0.24 `SparseColMat` and a `faer` sparse LU direct solve, plus model
//!   problems in [`sparse::gallery`].
//! * [`krylov`]: CG, COCG, GMRES(m), BiCGStab, MINRES behind [`LinearOperator`] / [`Preconditioner`] with
//!   [`SolverOptions`] and [`SolveStats`] (iterations, true residual, history).
//! * [`precond`]: Jacobi, SSOR, ILU(0) and level-of-fill ILU(k).
//! * [`amg`]: algebraic multigrid as solver and preconditioner, with smoothed-aggregation or classical
//!   Ruge–Stüben ([`rsamg`]: C/F splitting, direct / standard interpolation) coarsening.
//! * [`ams`]: Hiptmair–Xu auxiliary-space Maxwell preconditioner for Nédélec H(curl) systems.
//! * [`gpu`]: GPU CSR SpMV and GPU-resident Jacobi-CG / BiCGStab (`wgpu`, f64 where supported, f32 + iterative
//!   refinement elsewhere), with a size threshold and CPU fallback.
//! * [`linsolve`]: one-call [`linsolve::solve`] with a method / preconditioner chosen from a spec string such as
//!   `"cg+amg"` or `"gmres(30)+ilu(1)"`.
//!
//! Finite elements:
//! * [`quad`]: Gauss rules on segments, triangles and tetrahedra (exact to a requested degree).
//! * [`mesh`]: simplex meshes (Tri3/Tet4 with optional curved P2 edges), boundary tags, generators.
//! * [`space`]: Lagrange P1/P2, lowest-order Nedelec H(curl) and Raviart-Thomas RT0 H(div) spaces.
//! * [`weakform`]: coefficient-form scalar PDE with Dirichlet / Neumann / Robin conditions, generic
//!   over `f64` and `Dual64` for forward sensitivities.
//! * [`assembly`]: scalar assembly, stationary / BDF2 transient / eigen solves, error norms, fluxes.
//! * [`direct`]: faer sparse Cholesky / LU and Dirichlet elimination ([`direct::Reduction`]).
//! * [`eigen`]: shift-invert block subspace iteration for K x = lambda M x.
//! * [`maxwell`]: curl-curl assembly and PEC cavity eigenmodes with gradient deflation.
//! * [`mixed`]: RT0-P0 mixed Poisson.
//! * [`dg`]: discontinuous Galerkin (SIPG diffusion, upwind advection) on broken P1 / P2 triangles.
//! * [`weakform_ast`]: weak forms written as expressions (parser, bilinear split, assembly generic over `Dual64`).
//! * [`vibroacoustic`]: two-way structural–acoustic coupling (FE cavity, modal structure, coupled modes,
//!   monolithic harmonic response with an interface power balance) and the `vibroacoustic_cavity`
//!   model component ([`vibroacoustic_cavity`]).
//! * [`solid`]: small-strain solid toolkit (mortar contact with TCC/ECC, J/K and cohesive-zone
//!   fracture, periodic RVE homogenization, micromechanics, draping, cure kinetics, cyclic symmetry,
//!   submodeling).
//! * [`field2d`]: the `pde_field_2d` model component.
//! * [`fvm`]: unstructured cell-centred finite-volume incompressible flow (SIMPLEC / PISO, Rhie–Chow, k-ω SST,
//!   energy / Boussinesq) and the `fvm_flow_2d` component.

pub mod accel;
pub mod amg;
pub mod ams;
pub mod gpu;
pub mod krylov;
pub mod linsolve;
pub mod precond;
pub mod rsamg;
pub mod sparse;

// ---- further pde modules (FE spaces / assemblers, finite volumes) are declared below ----

pub mod assembly;
pub mod dg;
pub mod direct;
pub mod domain_docs;
pub mod eigen;
pub mod field2d;
pub mod field2d_params;
pub mod fvm;
pub mod maxwell;
pub mod mesh;
pub mod mixed;
pub mod quad;
pub mod rf;
pub mod rf_topopt_comps;
pub mod solid;
pub mod space;
pub mod topopt;
pub mod vibroacoustic;
pub mod vibroacoustic_cavity;
pub mod weakform;
pub mod weakform_ast;

pub use amg::{Amg, AmgInfo, AmgOptions, Coarsening, Cycle, Prolongation, Smoother};
pub use ams::{Ams, AmsOptions};
pub use domain_docs::{channel_notes, defs, specific_help, validate};
pub use krylov::{
    IdentityPrecond, LinearOperator, Preconditioner, SolveStats, SolverOptions, StopReason, bicgstab, cg, cocg, gmres,
    minres,
};
pub use linsolve::{LinearSolverConfig, Method, PrecondKind};
pub use precond::{Ilu, Jacobi, Ssor};
pub use rsamg::{RsInterpolation, RsOptions};
pub use sparse::{C64, CsrMatrix, Scalar};
