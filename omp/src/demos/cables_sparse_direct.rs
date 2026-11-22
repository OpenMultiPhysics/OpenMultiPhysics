#![allow(unused_imports)]
use super::*;
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut p = super::cable_mass::build();
    p.name = "Hanging cable (multithreaded sparse solver)".into();
    p.description = "The hanging-cable model solved with the multithreaded sparse direct solver, after demo_FEA_cablesMKL: Intel oneMKL Pardiso (ChSolverPardisoMKL) where available, Apple Accelerate's sparse QR on Apple Silicon.".into();
    p.study.solver = Some(crate::model::LinearSolver::PardisoMkl);
    p
}
