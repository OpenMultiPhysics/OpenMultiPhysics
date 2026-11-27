//! Surface stress of Reissner shells: a square plate simply supported on its four edges (edge nodes
//! held in place, free to rotate) under a uniform pressure q has the centre bending moment
//! M = 0.0479·q·a² (ν = 0.3; Timoshenko & Woinowsky-Krieger, Table 8), so the largest principal
//! surface stress is 6·M/h².

mod common;
use common::*;

#[test]
fn reissner_plate_bending_stress() {
    let (a, h, e, nu, q) = (0.5f64, 0.002f64, 2.1e11f64, 0.3f64, 200.0f64);
    let mut bld = B::new("plate", "");
    let pl = bld.add("plate", "Panel", 300.0, 200.0, &[("lx", n(a)), ("ly", n(a)), ("nx", i(20)), ("ny", i(20)), ("t", n(h)), ("E", n(e)), ("nu", n(nu)), ("rho", n(7800.0))]);
    for (k, edge) in ["edge x0", "edge x1", "edge y0", "edge y1"].iter().enumerate() {
        let prm: Vec<(&str, Value)> = ["cx", "cy", "cz", "crx", "cry", "crz"].iter().map(|c| (*c, b(!c.starts_with("cr")))).collect();
        let s = bld.add("fixed_support", &format!("Pin {edge}"), 100.0, 60.0 + 80.0 * k as f32, &prm);
        bld.con(s, "to", pl, edge);
    }
    let pr = bld.add("pressure", "Load", 500.0, 200.0, &[("p", n(q)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
    bld.con(pr, "surface", pl, "surface");
    let mut p = bld.p;
    static_study(&mut p);
    p.study.static_nonlinear = false;
    let r = run(&p, 0);
    let exact = 6.0 * 0.0479 * q * a * a / (h * h);
    let got = last(&r, "Panel", "max principal stress");
    assert!(rel(got, exact) < 0.05, "max principal {got:.6e} vs {exact:.6e}");
}
