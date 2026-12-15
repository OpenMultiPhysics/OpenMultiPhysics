#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Friction clutch engaging between a spinning engine inertia and a resting load inertia.
/// Slip rate with the clutch saturated at T_max: d(ω₁ − ω₂)/dt = −T_max·(1/J₁ + 1/J₂); lock-up after
/// t_lock = t_engage + ω₀/(T_max·(1/J₁ + 1/J₂)); locked speed J₁ω₀/(J₁ + J₂); energy dissipated ½·J₁J₂/(J₁ + J₂)·ω₀².
pub fn build() -> Project {
    let (j1, j2, w0, tmax, t_eng) = (0.5, 0.25, 100.0, 20.0, 0.1);
    let t_lock = t_eng + w0 / (tmax * (1.0 / j1 + 1.0 / j2));
    let mut b = B::new(
        "Friction clutch lock-up between two inertias",
        &format!(
            "An engine inertia J₁ = {j1} kg·m² spins at {w0} rad/s; a resting load inertia J₂ = {j2} kg·m² is coupled to it through a friction clutch of capacity T_max = {tmax} N·m that is engaged by a modulation step from 0 to 1 at {t_eng} s (1 ms ramp). The clutch slips with its full capacity: the engine decelerates at T_max/J₁ = 40 rad/s², the load accelerates at T_max/J₂ = 80 rad/s², the slip speed falls at 120 rad/s². \
Check: lock-up at t = t_engage + ω₀/(T_max·(1/J₁ + 1/J₂)) = {t_lock:.4} s; both inertias then turn at J₁ω₀/(J₁ + J₂) = 66.67 rad/s; the clutch has dissipated ½·J₁J₂/(J₁ + J₂)·ω₀² = 833.3 J (obtained 831.8 J, the engagement ramp and the output interval cause the 0.2 %). The clutch is a unilateral (variational inequality) constraint and needs the PSOR solver, which this example selects."
        ),
    );
    let e = b.add("shaft", "Engine", 80.0, 120.0, &[("inertia", n(j1)), ("speed0", n(w0))]);
    let c = b.add("clutch", "Clutch", 300.0, 120.0, &[("tmax", n(tmax)), ("modulation", f(FnSpec::Step { t0: t_eng, y0: 0.0, t1: t_eng + 0.001, y1: 1.0 }))]);
    let l = b.add("shaft", "Load", 520.0, 120.0, &[("inertia", n(j2))]);
    b.con(c, "A", e, "shaft");
    b.con(c, "B", l, "shaft");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.solver = Some(omp_core::model::LinearSolver::Psor);
    s.t_end = 1.2;
    s.dt = 5e-4;
    s.out_dt = 2e-3;
    b.p
}
