//! `LinearSolver::pardiso_advice`: advice to switch to the multithreaded direct solver (Pardiso MKL, Apple Accelerate on
//! macOS). The rule is the one in its documentation (specification, no numerical reference): advice only when the solver is
//! compiled in, the study uses one of the two default direct solvers (SparseLU / SparseQR; an explicitly chosen VI / ADMM /
//! MUMPS / Pardiso solver is left alone), the model has FE parts (fe_line / fe_shell / fe_solid), and nothing needs a VI
//! solver: no clutch, brake or freewheel (slipping) and no NSC contact. Every exclusion is checked on a model that
//! has the advice without it. Without the solver in the build every model gets `None`.

use crate::common::*;
use omp::model::{ContactMethod, LinearSolver};

fn available() -> bool {
    LinearSolver::PardisoMkl.available()
}

fn fe_model() -> Project {
    let mut p = Project::default();
    p.add("fe_line", [0.0, 0.0]);
    p
}

#[test]
fn advice_is_given_for_fe_models_with_the_default_direct_solvers() {
    let mut p = fe_model();
    if !available() {
        assert!(LinearSolver::pardiso_advice(&p).is_none(), "solver not compiled in: no advice");
        return;
    }
    // default study: SparseQR
    let a = LinearSolver::pardiso_advice(&p).expect("FE model, default solver");
    assert!(a.contains("1 FE part ") && !a.contains("1 FE parts"), "{a}");
    assert!(a.contains(LinearSolver::PardisoMkl.label()), "{a}");
    assert!(a.contains(LinearSolver::SparseQR.label()), "{a}");

    // SparseLU is the other default direct solver
    p.study.solver = Some(LinearSolver::SparseLU);
    let a = LinearSolver::pardiso_advice(&p).expect("SparseLU");
    assert!(a.contains(LinearSolver::SparseLU.label()), "{a}");
    p.study.solver = None;
    p.study.solver_qr = false;
    assert!(LinearSolver::pardiso_advice(&p).expect("solver_qr off means SparseLU").contains("SparseLU"));

    // plural, and every FE kind counts
    p.study.solver_qr = true;
    p.add("fe_shell", [100.0, 0.0]);
    p.add("fe_solid", [200.0, 0.0]);
    let a = LinearSolver::pardiso_advice(&p).unwrap();
    assert!(a.contains("3 FE parts"), "{a}");
    for kind in ["fe_line", "fe_shell", "fe_solid"] {
        let mut q = Project::default();
        q.add(kind, [0.0, 0.0]);
        assert!(LinearSolver::pardiso_advice(&q).is_some(), "{kind} is an FE part");
    }

    // SMC contact does not exclude, a model without contact components neither
    let mut q = fe_model();
    q.add("floor", [0.0, 100.0]);
    assert!(LinearSolver::pardiso_advice(&q).is_some(), "SMC contact (default)");
    q.study.contact_method = ContactMethod::Nsc;
    q.components.retain(|c| c.kind != "floor");
    assert!(LinearSolver::pardiso_advice(&q).is_some(), "NSC study without any contact component");
}

#[test]
fn no_advice_without_fe_parts() {
    let mut p = Project::default();
    p.add("body", [0.0, 0.0]);
    assert!(LinearSolver::pardiso_advice(&p).is_none());
    assert!(LinearSolver::pardiso_advice(&Project::default()).is_none());
}

#[test]
fn no_advice_for_explicitly_chosen_other_solvers() {
    let mut p = fe_model();
    for s in [
        LinearSolver::PardisoMkl,
        LinearSolver::Mumps,
        LinearSolver::Admm,
        LinearSolver::BarzilaiBorwein,
        LinearSolver::Apgd,
        LinearSolver::Psor,
    ] {
        p.study.solver = Some(s);
        assert!(LinearSolver::pardiso_advice(&p).is_none(), "{} is a deliberate choice", s.label());
    }
}

#[test]
fn no_advice_with_clutch_brake_or_freewheel() {
    if !available() {
        // the exclusion rules are only observable when advice can be given at all
        skip_note("no_advice_with_clutch_brake_or_freewheel: PARDISO is not available in this build");
        return;
    }
    assert!(LinearSolver::pardiso_advice(&fe_model()).is_some(), "reference: the FE model alone gets advice");
    for kind in ["clutch", "brake", "freewheel"] {
        let mut p = fe_model();
        p.add(kind, [0.0, 100.0]);
        assert!(LinearSolver::pardiso_advice(&p).is_none(), "a {kind} slips and needs a VI solver");
    }
}

#[test]
fn no_advice_with_nsc_contact() {
    if !available() {
        skip_note("no_advice_with_nsc_contact: PARDISO is not available in this build");
        return;
    }
    let mut p = fe_model();
    p.add("floor", [0.0, 100.0]);
    p.study.contact_method = ContactMethod::Nsc;
    assert!(LinearSolver::pardiso_advice(&p).is_none(), "NSC contact is a complementarity problem");
    p.study.contact_method = ContactMethod::Smc;
    assert!(LinearSolver::pardiso_advice(&p).is_some(), "same model with SMC contact gets advice");

    // an FE part with contact switched on counts as a contact component, one with contact "None" does not
    let mut q = Project::default();
    let id = q.add("fe_solid", [0.0, 0.0]);
    q.study.contact_method = ContactMethod::Nsc;
    q.set(id, "contact", Value::Choice("None".into()));
    assert!(LinearSolver::pardiso_advice(&q).is_some(), "FE part without contact under NSC");
    q.set(id, "contact", Value::Choice("Surface mesh (faces)".into()));
    assert!(LinearSolver::pardiso_advice(&q).is_none(), "FE part with contact under NSC");
}
