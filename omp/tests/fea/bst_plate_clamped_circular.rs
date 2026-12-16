//! Circular BST thin-shell plate clamped along its edge under a uniform pressure: linear static, radius R = 0.2 m,
//! element size R/40 = 5 mm, h = 2 mm, E = 2.1e11 Pa, ν = 0.3, q = 0.02 Pa. Kirchhoff plate theory (Timoshenko &
//! Woinowsky-Krieger), D = E·h³/(12(1 − ν²)) = 153.85 N·m: centre deflection w = q·R⁴/(64·D) = 3.25e-9 m.
//! The boundary nodes of the triangle mesh lie on the circle (the convergence at R/10 … R/40 is checked in
//! `shell_circular_plate_convergence`); on the earlier mesh with nodes up to 0.4 element sizes off the circle the
//! error was 1.18 / 1.11 / 1.06 / 1.03 × at R/5 / R/10 / R/20 / R/40 (first order). Tolerance: 1.5 %
//! (discretization error of the triangle shell at R/40).

use crate::common::*;

#[test]
fn bst_plate_clamped_circular() {
    let (ra, q, size) = (0.2f64, 0.02f64, 0.005f64);
    let ring: Vec<[f64; 3]> = (0..720)
        .map(|k| {
            let t = (k as f64 * 0.5).to_radians();
            [ra * t.cos(), ra * t.sin(), 0.0]
        })
        .collect();
    let edge = fe::Area {
        name: "edge".into(),
        sel: vec![fe::Selector::Paint { pts: ring, radius: 0.45 * size }],
        surface_only: true,
    };
    let mut bld = B::new("circular plate", "");
    let sh = bst_shell(&mut bld, 0.3, size);
    bld.set_fe(sh, shell(vec![union(Shape::Circle { center: [0.0, 0.0], r: ra })], vec![edge, all_area("all")]));
    bld.fix(sh, "edge", 100.0, 200.0);
    let pr = bld.add("pressure", "Load", 500.0, 200.0, &[("p", n(q)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
    bld.con(pr, "surface", sh, "all");
    let mut p = bld.p;
    static_study(&mut p);
    p.study.static_nonlinear = false;
    let r = run(&p, 0);
    let exact = q * ra.powi(4) / (64.0 * bst_plate_stiffness(0.3));
    let w = last(&r, "Plate", "part max displacement |u|");
    println!("clamped circular plate: w = {w:.6e} ({:.4}× plate theory)", w / exact);
    assert!(rel(w, exact) < 0.015, "{w:.6e} vs {exact:.6e}");
}
