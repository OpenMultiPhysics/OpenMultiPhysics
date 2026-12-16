//! Bending of BST thin shells: a square plate (a = 0.5 m, h = 2 mm, ν = 0.3) simply supported on its four
//! edges (edge nodes held in place, free to rotate) under a uniform pressure q, element size a/25. Kirchhoff
//! plate theory (Timoshenko & Woinowsky-Krieger, Table 8): centre deflection w = 0.00406·q·a⁴/D,
//! D = E·h³/(12(1 − ν²)), centre bending moment M = 0.0479·q·a², so the largest principal surface stress is
//! 6·M/h² (stress recovery σ = n/h ± 6·m/h²).

use crate::common::*;

#[test]
fn bst_plate_bending_stress() {
    let (a, h, e, nu, q) = (0.5f64, 0.002f64, 2.1e11f64, 0.3f64, 2.0f64);
    let mut bld = B::new("plate", "");
    let sh = bld.add(
        "fe_shell",
        "Plate",
        300.0,
        100.0,
        &[
            ("element", ch("BST thin shell (triangle)")),
            ("size", n(0.02)),
            ("min_size", n(0.02)),
            ("t", n(h)),
            ("E", n(e)),
            ("nu", n(nu)),
            ("rho", n(7800.0)),
            ("gravity", b(false)),
        ],
    );
    let edges = ["x0", "x1", "y0", "y1"];
    let areas = vec![
        plane_area("x0", [0.0; 3], [1.0, 0.0, 0.0]),
        plane_area("x1", [a, 0.0, 0.0], [1.0, 0.0, 0.0]),
        plane_area("y0", [0.0; 3], [0.0, 1.0, 0.0]),
        plane_area("y1", [0.0, a, 0.0], [0.0, 1.0, 0.0]),
        all_area("surface"),
    ];
    bld.set_fe(sh, shell(vec![union(Shape::Rect { center: [0.5 * a, 0.5 * a], size: [a, a], angle: 0.0 })], areas));
    for (k, edge) in edges.iter().enumerate() {
        let prm: Vec<(&str, Value)> =
            ["cx", "cy", "cz", "crx", "cry", "crz"].iter().map(|c| (*c, b(!c.starts_with("cr")))).collect();
        let s = bld.add("fixed_support", &format!("Pin {edge}"), 100.0, 60.0 + 80.0 * k as f32, &prm);
        bld.con(s, "to", sh, edge);
    }
    let pr = bld.add("pressure", "Load", 500.0, 100.0, &[("p", n(q)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
    bld.con(pr, "surface", sh, "surface");
    let mut p = bld.p;
    static_study(&mut p);
    p.study.static_nonlinear = false;
    let r = run(&p, 0);
    let d = e * h.powi(3) / (12.0 * (1.0 - nu * nu));
    let w_exact = 0.00406 * q * a.powi(4) / d;
    let w = last(&r, "Plate", "part max displacement |u|");
    let s_exact = 6.0 * 0.0479 * q * a * a / (h * h);
    let s = last(&r, "Plate", "max principal stress");
    println!("w = {w:.6e} ({:.4}× plate theory), max principal stress {s:.6e} ({:.4}×)", w / w_exact, s / s_exact);
    assert!(rel(w, w_exact) < 0.02, "centre deflection {w:.6e} vs {w_exact:.6e}");
    assert!(rel(s, s_exact) < 0.02, "max principal stress {s:.6e} vs {s_exact:.6e}");
}
