//! Model checks of circuits: node voltages left undefined by current-source cut-sets or (in a DC operating
//! point) by capacitors, circuit components in modal / frequency studies of a mechanical model, machine data,
//! machines on shafts without inertia, and the stability of the explicit motor ↔ shaft coupling
//! (DC motor on a voltage source: Δt < J·R_a/k²).

use crate::common::*;
use omp::model::LinearSolver;
use omp::validate::validate;

fn issues(p: &Project, error: bool) -> Vec<String> {
    validate(p).into_iter().filter(|i| i.error == error).map(|i| i.text(p)).collect()
}

#[test]
fn circuit_validation_rules() {
    // two current sources in series: the middle node is undefined
    let mut b = B::new("x", "");
    let g = b.add("el_ground", "GND", 0.0, 0.0, &[]);
    let i1 = b.add("el_isource", "I1", 0.0, 0.0, &[]);
    let i2 = b.add("el_isource", "I2", 0.0, 0.0, &[]);
    let r = b.add("el_resistor", "R", 0.0, 0.0, &[]);
    b.con(i1, "n", g, "p");
    b.con(i1, "p", i2, "n");
    b.con(i2, "p", r, "p");
    b.con(r, "n", g, "p");
    assert!(issues(&b.p, true).iter().any(|e| e.contains("only through current sources")), "{:?}", issues(&b.p, true));
    // a resistor across one source removes the cut-set
    let rr = b.add("el_resistor", "Rpar", 0.0, 0.0, &[]);
    b.con(rr, "p", i1, "p");
    b.con(rr, "n", g, "p");
    assert!(!issues(&b.p, true).iter().any(|e| e.contains("current sources")), "{:?}", issues(&b.p, true));
    // series capacitors: fine in a transient run, no DC path in a Static study
    let mut b = B::new("x", "");
    let g = b.add("el_ground", "GND", 0.0, 0.0, &[]);
    let v = b.add("el_vsource", "V", 0.0, 0.0, &[]);
    let c1 = b.add("el_capacitor", "C1", 0.0, 0.0, &[]);
    let c2 = b.add("el_capacitor", "C2", 0.0, 0.0, &[]);
    b.con(v, "p", c1, "p");
    b.con(v, "n", g, "p");
    b.con(c1, "n", c2, "p");
    b.con(c2, "n", g, "p");
    b.p.study.kind = StudyKind::Transient;
    assert!(issues(&b.p, true).is_empty(), "{:?}", issues(&b.p, true));
    b.p.study.kind = StudyKind::Static;
    assert!(issues(&b.p, true).iter().any(|e| e.contains("no DC path")), "{:?}", issues(&b.p, true));
    // circuit next to mechanics in a modal analysis: warned
    let mut p = demo_id("el_dc_generator_brake");
    p.study.kind = StudyKind::Modal;
    assert!(issues(&p, false).iter().any(|e| e.contains("modal and frequency-domain")));
    // machine data out of range
    let mut p = demo_id("el_dc_generator_brake");
    let m = p.components.iter().find(|c| c.name == "Generator").unwrap().id;
    p.set(m, "la", n(0.0));
    assert!(issues(&p, true).iter().any(|e| e.contains("machine data")), "{:?}", issues(&p, true));
    // explicit coupling: 2 g·m² flywheel, k²/R_a = 0.01 N·m·s → τ = 0.2 s; fine at 1 ms, warned at 0.2 s. With the direct
    // solvers the damping is also held implicitly (damper on the shaft) and the step is not limited, so use a rigid-body VI solver
    let mut p = demo_id("el_dc_generator_brake");
    p.study.solver = Some(LinearSolver::BarzilaiBorwein);
    assert!(!issues(&p, false).iter().any(|e| e.contains("coupling is explicit")));
    p.study.dt = 0.2;
    assert!(issues(&p, false).iter().any(|e| e.contains("coupling is explicit")), "{:?}", issues(&p, false));
    // rotor inertia set on a machine whose shaft is wired: not used
    let mut p = demo_id("el_dc_generator_brake");
    assert!(!issues(&p, false).iter().any(|e| e.contains("rotor inertia")), "{:?}", issues(&p, false));
    p.set(m, "j", n(0.02));
    assert!(issues(&p, false).iter().any(|e| e.contains("rotor inertia")));
    // every circuit and heat example is still valid
    for d in demos().into_iter().filter(|d| d.id.starts_with("el_") || d.id.starts_with("th_")) {
        let p = (d.build)();
        assert!(issues(&p, true).is_empty(), "{}: {:?}", d.id, issues(&p, true));
    }
}
