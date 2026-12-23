//! Inverting amplifier with a finite-gain op amp (VCVS, open-loop gain A = 10⁴, output = A·(v+ − v−)),
//! R1 = 1 kΩ, R2 = 10 kΩ, 1 V input (Static study, DC operating point):
//! G = −(R2/R1) / (1 + (1 + R2/R1)/A).

use crate::common::*;

#[test]
fn inverting_amplifier_closed_loop_gain() {
    let (r1v, r2v, a) = (1e3, 1e4, 1e4);
    let mut b = B::new("inv amp", "");
    let g = b.add("el_ground", "GND", 0.0, 0.0, &[]);
    let v = b.add("el_vsource", "Vin", 0.0, 0.0, &[("dc", n(1.0))]);
    let r1 = b.add("el_resistor", "R1", 0.0, 0.0, &[("r", n(r1v))]);
    let r2 = b.add("el_resistor", "R2", 0.0, 0.0, &[("r", n(r2v))]);
    let op = b.add("el_vcvs", "OpAmp", 0.0, 0.0, &[("mu", n(a))]);
    let vo = b.add("el_voltmeter", "Vout", 0.0, 0.0, &[]);
    b.con(v, "p", r1, "p");
    b.con(v, "n", g, "p");
    b.con(r1, "n", r2, "p");
    b.con(op, "cn", r1, "n");
    b.con(op, "cp", g, "p");
    b.con(op, "n", g, "p");
    b.con(op, "p", r2, "n");
    b.con(vo, "p", op, "p");
    b.con(vo, "n", g, "p");
    let mut p = b.p;
    p.study.kind = StudyKind::Static;
    p.study.gravity = [0.0; 3];
    let r = run(&p, 0);
    let exact = -(r2v / r1v) / (1.0 + (1.0 + r2v / r1v) / a);
    let got = last(&r, "Vout", "voltage");
    println!("{got} V vs {exact} V");
    assert_rel_below(got, exact, 1e-6, "finite-gain inverting amplifier output");
}
