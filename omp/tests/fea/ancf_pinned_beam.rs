//! Pins on beams: a simply supported beam (a pin at one end, a roller at the other) under a
//! mid-span load P deflects by δ = P·L³/(48·E·I). A "pin" (Fixed Support with the rotations
//! released) must leave the section free to turn, also for the ANCF beams whose nodes carry slope
//! vectors (a clamped end would give the propped-cantilever value 7·P·L³/(768·E·I)).

use crate::common::*;

fn mid_deflection(element: &str) -> f64 {
    let mut bld = B::new("simply supported", "");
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
            ("E", n(2e11)),
            ("nu", n(0.0)),
            ("rho", n(1000.0)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(bm, line(vec![[0.0; 3], [1.0, 0.0, 0.0]], vec![near_area("mid", [0.5, 0.0, 0.0])]));
    // pin: translations fixed (and the twist about the beam axis, for the rotational nodes)
    let pin = bld.add("fixed_support", "Pin", 100.0, 100.0, &[("cry", b(false)), ("crz", b(false))]);
    bld.con(pin, "to", bm, "end A");
    let roller = bld.add(
        "fixed_support",
        "Roller",
        100.0,
        200.0,
        &[("cx", b(false)), ("crx", b(false)), ("cry", b(false)), ("crz", b(false))],
    );
    bld.con(roller, "to", bm, "end B");
    let ld =
        bld.add("force", "Load", 500.0, 100.0, &[("dir", v3(0.0, 0.0, -100.0)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
    bld.con(ld, "to", bm, "mid");
    let mut p = bld.p;
    static_study(&mut p);
    p.study.static_nonlinear = false;
    let r = run(&p, 0);
    -last(&r, "Beam", "mid displacement z")
}

#[test]
fn ancf_pinned_beam() {
    let (l, e, w, p) = (1.0f64, 2e11f64, 0.02f64, 100.0f64);
    let i = w.powi(4) / 12.0;
    let exact = p * l.powi(3) / (48.0 * e * i);
    let mut fails = vec![];
    for el in ["Euler beam", "ANCF beam 3243", "ANCF beam 3333"] {
        let got = mid_deflection(el);
        if rel(got, exact) >= 0.02 {
            fails.push(format!("{el}: {got:.5e} vs {exact:.5e} (propped cantilever {:.5e})", 7.0 / 16.0 * exact));
        }
    }
    assert!(fails.is_empty(), "{fails:#?}");
}
