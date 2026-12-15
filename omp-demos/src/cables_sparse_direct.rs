#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut p = super::cable_mass::build();
    p.name = "Hanging cable (multithreaded sparse solver)".into();
    p.description = "The hanging-cable model solved with the multithreaded sparse direct solver, after demo_FEA_cablesMKL: Intel oneMKL Pardiso (ChSolverPardisoMKL) where available, Apple Accelerate's sparse QR on Apple Silicon. Check: the same result as the model with the default solver (mass speed 4.25 m/s at 0.573 s, see the hanging cable; a rigid 1 m string would give 4.43 m/s at 0.592 s).".into();
    p.study.solver = Some(omp_core::model::LinearSolver::PardisoMkl);
    p
}
