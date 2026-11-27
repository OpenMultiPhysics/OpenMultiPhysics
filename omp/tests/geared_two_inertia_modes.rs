//! Torsional modes through a gear: ground –k1– J1 –k2– J2 –(gear ω3 = n·ω2)– J3. The gear makes J2
//! and J3 one inertia J2' = J2 + n²·J3, so ω² are the eigenvalues of
//! K = [[k1 + k2, −k2], [−k2, k2]], M = diag(J1, J2').

mod common;
use common::*;

#[test]
fn geared_two_inertia_modes() {
    let (k1, k2, j1, j2, j3, nr) = (5.0e4, 2.0e4, 1.2, 0.4, 0.8, -0.5);
    let mut bld = B::new("geared shafts", "");
    let g = bld.add("shaft_ground", "Ground", 0.0, 0.0, &[]);
    let s1 = bld.add("shaft", "J1", 100.0, 0.0, &[("inertia", n(j1))]);
    let s2 = bld.add("shaft", "J2", 200.0, 0.0, &[("inertia", n(j2))]);
    let s3 = bld.add("shaft", "J3", 300.0, 0.0, &[("inertia", n(j3))]);
    let c1 = bld.add("torsion_spring", "K1", 50.0, 50.0, &[("k", n(k1)), ("c", n(0.0))]);
    let c2 = bld.add("torsion_spring", "K2", 150.0, 50.0, &[("k", n(k2)), ("c", n(0.0))]);
    let gr = bld.add("gear", "Gear", 250.0, 50.0, &[("ratio", n(nr))]);
    bld.con(c1, "A", g, "shaft");
    bld.con(c1, "B", s1, "shaft");
    bld.con(c2, "A", s1, "shaft");
    bld.con(c2, "B", s2, "shaft");
    bld.con(gr, "in", s2, "shaft");
    bld.con(gr, "out", s3, "shaft");
    let mut p = bld.p;
    p.study.kind = StudyKind::Modal;
    p.study.n_modes = 2;
    p.study.gravity = [0.0; 3];
    let r = run(&p, 0);
    let j2e = j2 + nr * nr * j3;
    // det(K − ω²M) = 0
    let (a, bb, c) = (j1 * j2e, -((k1 + k2) * j2e + k2 * j1), (k1 + k2) * k2 - k2 * k2);
    let d = (bb * bb - 4.0 * a * c).sqrt();
    let w = [((-bb - d) / (2.0 * a)).sqrt(), ((-bb + d) / (2.0 * a)).sqrt()];
    assert!(r.modes.len() >= 2, "{} modes", r.modes.len());
    for k in 0..2 {
        let f = w[k] / (2.0 * std::f64::consts::PI);
        assert!(rel(r.modes[k].freq, f) < 5e-3, "mode {k}: {} Hz vs {f}", r.modes[k].freq);
    }
}
