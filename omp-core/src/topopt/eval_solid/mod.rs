//! Unstructured 2D (`Tri3` / `Tri6`, plane stress & plane strain) and 3D (`Tet4` / `Tet10`)
//! structural and thermal finite-element evaluators with exact discrete adjoints directly on
//! [`crate::fe::Mesh`] (with multi-region `elem_region` support).
//!
//! # Capabilities
//!
//! * **Element Kinematics ([`SolidFemWorkspace`]):** Isoparametric `Tri3`, `Tri6`, `Tet4`, and
//!   `Tet10` shape functions matching the project's Chrono/OMP mid-edge node conventions
//!   (`Tri6`: `01, 12, 20`; `Tet10`: `01, 12, 20, 03, 13, 23`), strain-displacement matrices
//!   $\mathbf{B}_e$, unit-modulus stiffness $\hat{\mathbf{K}}_e$, SPD consistent and HRZ-lumped
//!   mass $\hat{\mathbf{M}}_e$, thermal conductivity $\hat{\mathbf{K}}_{T,e}$, and thermo-elastic
//!   coupling $\hat{\mathbf{C}}_{\text{th},e}$.
//! * **Linear Solver Dispatch ([`SolidLinearSolver`]):** `Auto` selects `faer` sparse Cholesky
//!   (`Llt` with cached `SymbolicLlt`) for `n_free <= 50_000` and AMG-PCG (`omp::pde::amg` /
//!   `rsamg` + `omp::pde::krylov::cg`, falling back to `Jacobi`-PCG) for larger 3D problems.
//! * **Static $k=0$ Cyclic Symmetry ([`CyclicStaticReduction`]):** Reuses the rotation
//!   convention of [`crate::pde::solid::cyclic`] to form SPD reduced systems
//!   $\mathbf{T}^T\mathbf{K}\mathbf{T}\mathbf{q} = \mathbf{T}^T(\mathbf{f} - \mathbf{K}\mathbf{u}_0)$.
//! * **Centrifugal Rotor Overspeed Stress ([`solve_rotor_centrifugal_stress`]):** Multi-region
//!   2D sector stress with `Bonded`, `NoTensionRadialTransfer` (zero inward tension, exact
//!   magnet centrifugal force balance on outer pocket walls), and `ActiveSetGapContact` models.
//! * **General TopOpt Adjoint Evaluators:** Multi-load compliance, $qp$-relaxed KS/$P$-norm
//!   von Mises stress, compliant mechanisms, modal eigenfrequency maximization (RAMP + soft-min
//!   KS via [`sym_eigs`]), steady thermal conduction (compliance & KS $T_{\max}$
//!   with Robin convection and nonzero Dirichlet temperatures), and coupled thermo-elasticity.
//!
//! # References
//!
//! * O. C. Zienkiewicz, R. L. Taylor, *The Finite Element Method*, Vol. 1, 5th ed., 2000.
//! * S. P. Timoshenko, J. N. Goodier, *Theory of Elasticity*, 3rd ed., McGraw-Hill, 1970 (§15, §32).
//! * D. L. Thomas, "Dynamics of rotationally periodic structures", *IJNME* 14:81–102, 1979.
//! * M. Bruggi, "On an alternative approach to stress constraints relaxation in topology
//!   optimization", *Comput. Struct.* 86:1819–1829, 2008.
//! * C. Le, J. Norato, T. Bruns, C. Ha, D. Tortorelli, "Stress-based topology optimization for
//!   continua", *Struct. Multidisc. Optim.* 41:605–628, 2010.
//! * O. Sigmund, "On the design of compliant mechanisms using topology optimization", *Mech.
//!   Struct. Mach.* 25:493–524, 1997.
//! * N. L. Pedersen, "Maximization of eigenvalues using topology optimization", *Struct.
//!   Multidisc. Optim.* 20:2–11, 2000; M. Stolpe, K. Svanberg, *SMO* 22:116–124, 2001.

mod rotor;
mod solver;
mod structural;
mod thermal_buckling;
mod workspace;

#[cfg(test)]
mod tests;

pub use rotor::{
    MagnetLoadModel, MagnetMaterialSpec, RotorMaterialSpec, RotorStressConfig, RotorStressResult, ShaftBoreBc,
    solve_rotor_centrifugal_stress,
};
pub use solver::{
    ConductivityInterpolation, CyclicStaticReduction, DEFAULT_CHOLESKY_MAX_FREE_DOFS, LinearSolveSummary,
    MassInterpolation, SolidLinearSolver, SolidSolverCache, SolidSolverOptions, StiffnessInterpolation,
    StressAggregation, pair_sector_nodes, pair_sector_nodes_at_angle,
};
pub use structural::{
    ComplianceAndStressResult, ComplianceResult, LoadCase, MechanismEvalResult, ModalEvalResult, PortSpring,
    StressEvalResult, eval_compliance_and_ks_stress_unstructured, eval_compliance_density,
    eval_compliance_unstructured, eval_compliant_mechanism_unstructured, eval_ks_stress_unstructured,
    eval_modal_unstructured,
};
pub use thermal_buckling::{
    BucklingAggregation, BucklingEvalResult, RobinFace, ThermalEvalResult, ThermoElasticEvalResult,
    ThermoElasticObjective, eval_buckling_unstructured, eval_thermal_buckling_unstructured,
    eval_thermal_conduction_unstructured, eval_thermo_elastic_unstructured,
};
pub use workspace::{
    SolidFemWorkspace, WorkspaceNeeds, shape_eval, unit_constitutive_2d, unit_constitutive_3d, von_mises_sq_and_grad,
};
