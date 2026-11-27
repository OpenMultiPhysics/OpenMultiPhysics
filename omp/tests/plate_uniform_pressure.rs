//! Square plate clamped on all four edges under a uniform pressure q (Reissner shells, linear
//! static): centre deflection w = 0.00126·q·a⁴/D, D = E·h³/(12(1 − ν²)) (Timoshenko &
//! Woinowsky-Krieger, Table 35, ν = 0.3).

mod common;
use common::*;

#[test]
fn plate_uniform_pressure() {
    let (a, h, e, nu, q) = (0.5f64, 0.002f64, 2.1e11f64, 0.3f64, 200.0f64);
    let mut bld = B::new("plate", "");
    let pl = bld.add("plate", "Panel", 300.0, 200.0, &[("lx", n(a)), ("ly", n(a)), ("nx", i(16)), ("ny", i(16)), ("t", n(h)), ("E", n(e)), ("nu", n(nu)), ("rho", n(7800.0))]);
    for (k, edge) in ["edge x0", "edge x1", "edge y0", "edge y1"].iter().enumerate() {
        bld.fix(pl, edge, 100.0, 60.0 + 80.0 * k as f32);
    }
    let pr = bld.add("pressure", "Load", 500.0, 200.0, &[("p", n(q)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
    bld.con(pr, "surface", pl, "surface");
    let mut p = bld.p;
    static_study(&mut p);
    p.study.static_nonlinear = false;
    let r = run(&p, 0);
    let d = e * h.powi(3) / (12.0 * (1.0 - nu * nu));
    let exact = 0.00126 * q * a.powi(4) / d;
    let got = last(&r, "Panel", "center displacement z").abs();
    assert!(rel(got, exact) < 0.03, "{got:.6e} vs {exact:.6e}");
}
