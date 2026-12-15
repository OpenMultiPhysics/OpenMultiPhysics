#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};
use omp_core::subassembly as sub;

/// Three instances of one subassembly, an RC low-pass branch, on a common 5 V step. The branch is defined once
/// (resistor and capacitor with the ports `in` and `ref`); its resistance and capacitance are exposed parameters
/// that each instance sets itself.
pub fn build() -> Project {
    let mut b = B::new(
        "Subassembly - bank of RC branches",
        "Subassemblies: the resistor and the capacitor of an RC low-pass branch are defined once as the subassembly 'RC branch' with the ports 'in' and 'ref' and the exposed parameters R and C, and placed three times with different values \
(double-click a branch block to see its inside). A 5 V step drives all three branches. Each capacitor voltage follows v_C(t) = 5 V·(1 − exp(−t/τ)) with τ = R·C: branch 1 (1 kΩ, 1 µF) τ = 1 ms, branch 2 (2 kΩ, 1 µF) τ = 2 ms, \
branch 3 (2 kΩ, 2 µF) τ = 4 ms. Checks at t = 10 ms: 5.000 V, 4.966 V, 4.590 V. Results of the inner components are reached by path, e.g. 'Branch 2/C'.",
    );
    let v = b.add("el_vsource", "V1", 80.0, 220.0, &[("wave", ch("Pulse")), ("v1", n(0.0)), ("v2", n(5.0)), ("width", n(1.0)), ("period", n(0.0))]);
    let g = b.add("el_ground", "GND", 80.0, 380.0, &[]);
    // the branch, built on the model map and grouped
    let r = b.add("el_resistor", "R", 300.0, 60.0, &[("r", n(1e3))]);
    let c = b.add("el_capacitor", "C", 420.0, 60.0, &[("c", n(1e-6))]);
    b.con(r, "n", c, "p");
    let grouped = sub::group(&mut b.p, &[r, c], Some("RC branch")).expect("group the RC branch");
    let first = grouped.instance;
    // its ports and parameters, defined inside
    sub::enter(&mut b.p, first).expect("enter the RC branch");
    let id_of = |p: &Project, name: &str| p.components.iter().find(|x| x.name == name).map(|x| x.id).expect("inner component");
    let (ri, ci) = (id_of(&b.p, "R"), id_of(&b.p, "C"));
    sub::expose_port(&mut b.p, ri, "p", Some("in")).expect("port in");
    sub::expose_port(&mut b.p, ci, "n", Some("ref")).expect("port ref");
    sub::expose_param(&mut b.p, ri, "r", Some("R"), Some("Resistance")).expect("parameter R");
    sub::expose_param(&mut b.p, ci, "c", Some("C"), Some("Capacitance")).expect("parameter C");
    sub::exit(&mut b.p);
    // three instances with their own values
    b.p.rename(first, "Branch 1");
    if let Some(x) = b.p.comp_mut(first) {
        x.pos = [320.0, 100.0];
    }
    let second = sub::add_instance(&mut b.p, "RC branch", [320.0, 220.0], Some("Branch 2")).expect("instance 2");
    let third = sub::add_instance(&mut b.p, "RC branch", [320.0, 340.0], Some("Branch 3")).expect("instance 3");
    b.p.set(second, "R", n(2e3));
    b.p.set(third, "R", n(2e3));
    b.p.set(third, "C", n(2e-6));
    for inst in [first, second, third] {
        b.con(v, "p", inst, "in");
        b.con(inst, "ref", g, "p");
    }
    b.con(v, "n", g, "p");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 10e-3;
    s.dt = 1e-5;
    s.out_dt = 1e-4;
    b.p
}
