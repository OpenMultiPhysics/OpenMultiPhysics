//! Torsion and end moments of beams. A cantilever shaft twisted by a torque T at its tip turns by
//! θ = T·L/(G·J), with J = π·d⁴/32 for a circular section and Roark's torsion constant
//! J = b·t³·(1/3 − 0.21·(t/b)·(1 − (t/b)⁴/12)) for a b × t rectangle (the torque acts on a small
//! rigid body welded to the tip, whose roll angle is read). A bending moment M applied directly to
//! the tip node of a cantilever deflects it by δ = M·L²/(2·E·I).

use crate::common::*;

const E: f64 = 2e11;
const NU: f64 = 0.3;

fn shaft(element: &str, circular: bool, torque: f64) -> f64 {
    let mut bld = B::new("shaft", "");
    let mut prm = vec![
        ("element", ch(element)),
        ("size", n(0.05)),
        ("min_size", n(0.05)),
        ("wy", n(0.02)),
        ("wz", n(0.01)),
        ("E", n(E)),
        ("nu", n(NU)),
        ("rho", n(7800.0)),
        ("gravity", b(false)),
    ];
    if circular {
        prm.push(("section", ch("Circular")));
    }
    let bm = bld.add("fe_line", "Shaft", 300.0, 100.0, &prm);
    bld.set_fe(bm, line(vec![[0.0; 3], [1.0, 0.0, 0.0]], vec![]));
    bld.fix(bm, "end A", 100.0, 100.0);
    let hub = bld.add("body", "Hub", 500.0, 100.0, &[("density", n(1000.0)), ("pos", v3(1.0, 0.0, 0.0))]);
    bld.set_geom(hub, box_asset("Hub", [0.0; 3], [0.02, 0.02, 0.02], [0.0; 3]));
    bld.con(bm, "end B", hub, "frame");
    let t = bld.add(
        "force",
        "Torque",
        500.0,
        250.0,
        &[("type", ch("Moment")), ("dir", v3(torque, 0.0, 0.0)), ("fn", f(FnSpec::Const { v: 1.0 }))],
    );
    bld.con(t, "to", hub, "frame");
    let mut p = bld.p;
    static_study(&mut p);
    p.study.static_nonlinear = false;
    let r = run(&p, 0);
    last(&r, "Hub", "orientation roll (X)").to_radians()
}

fn moment_on_node(element: &str, m: f64) -> f64 {
    let mut bld = B::new("cantilever", "");
    let bm = bld.add(
        "fe_line",
        "Beam",
        300.0,
        100.0,
        &[
            ("element", ch(element)),
            ("size", n(0.05)),
            ("min_size", n(0.05)),
            ("wy", n(0.02)),
            ("wz", n(0.02)),
            ("E", n(E)),
            ("nu", n(NU)),
            ("rho", n(7800.0)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(bm, line(vec![[0.0; 3], [1.0, 0.0, 0.0]], vec![]));
    bld.fix(bm, "end A", 100.0, 100.0);
    let t = bld.add(
        "force",
        "Moment",
        500.0,
        100.0,
        &[("type", ch("Moment")), ("dir", v3(0.0, m, 0.0)), ("fn", f(FnSpec::Const { v: 1.0 }))],
    );
    bld.con(t, "to", bm, "end B");
    let mut p = bld.p;
    static_study(&mut p);
    p.study.static_nonlinear = false;
    let r = run(&p, 0);
    last(&r, "Beam", "end B displacement z")
}

#[test]
fn shaft_torsion_twist() {
    let (l, torque, g) = (1.0f64, 10.0f64, E / (2.0 * (1.0 + NU)));
    let d = 0.02f64;
    let j_circ = std::f64::consts::PI * d.powi(4) / 32.0;
    let (bb, tt) = (0.02f64, 0.01f64);
    let r = tt / bb;
    let j_rect = bb * tt.powi(3) * (1.0 / 3.0 - 0.21 * r * (1.0 - r.powi(4) / 12.0));
    let mut fails = vec![];
    for el in ["Euler beam", "IGA beam (Cosserat rod)", "Tapered Timoshenko beam", "Tapered Timoshenko beam (FPM)"] {
        for (what, circ, j) in [("circular", true, j_circ), ("rectangular", false, j_rect)] {
            let got = shaft(el, circ, torque);
            let exact = torque * l / (g * j);
            if rel(got, exact) >= 0.01 {
                fails.push(format!("{el} {what}: θ = {got:.5e} vs {exact:.5e} rad"));
            }
        }
        // bending moment M_y on the tip node: δz = −M·L²/(2EI) (a positive M_y turns +x towards −z)
        let m = 20.0;
        let i = 0.02f64.powi(4) / 12.0;
        let got = moment_on_node(el, m);
        let exact = -m * l * l / (2.0 * E * i);
        if rel(got, exact) >= 0.01 {
            fails.push(format!("{el} tip moment: δz = {got:.5e} vs {exact:.5e} m"));
        }
    }
    assert!(fails.is_empty(), "{fails:#?}");
}
