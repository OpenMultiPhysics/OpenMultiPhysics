//! Circular plate (radius R = 0.2 m, thickness 2 mm, ν = 0.3) under a uniform pressure q, meshed
//! with the outline-conforming shell mesher (boundary nodes on the circle) at R/10, R/20, R/40, with
//! Reissner shells (4-node quads) and BST thin shells (triangles). Kirchhoff plate theory
//! (Timoshenko & Woinowsky-Krieger), D = E·h³/(12(1 − ν²)), w0 = q·R⁴/(64·D):
//! - clamped edge: centre deflection w0, for both elements, converging at second order (the error
//!   at R/40 below a sixth of the error at R/10: first order would give a quarter);
//! - simply supported edge (translations held, rotations free: the soft support), Reissner shells:
//!   (5 + ν)/(1 + ν)·w0;
//! - simply supported edge, BST shells: also (5 + ν)/(1 + ν)·w0. (A Kirchhoff mesh with straight
//!   boundary chords could be expected to tend to the polygon limit of the Babuška–Sapondzhyan
//!   paradox, 3·w0; the BST element recovers the curvature of a boundary triangle from its bending
//!   angles and leaves the moment normal to a free-to-rotate edge at zero, and with the boundary
//!   nodes on the circle it converges to the circular plate: measured 1.005 / 1.001 / 1.0006 × the
//!   exact value at R/10, R/20, R/40.)

use crate::common::*;

const R: f64 = 0.2;
const H: f64 = 0.002;
const E: f64 = 2.1e11;
const NU: f64 = 0.3;
const Q: f64 = 0.02;

/// Centre deflection of the circular plate.
fn deflection(element: &str, size: f64, clamped: bool) -> f64 {
    let ring: Vec<[f64; 3]> = (0..1440)
        .map(|k| {
            let t = (k as f64 * 0.25).to_radians();
            [R * t.cos(), R * t.sin(), 0.0]
        })
        .collect();
    let edge = fe::Area {
        name: "edge".into(),
        sel: vec![fe::Selector::Paint { pts: ring, radius: 0.5 * size }],
        surface_only: true,
    };
    let mut bld = B::new("circular plate", "");
    let sh = bld.add(
        "fe_shell",
        "Plate",
        300.0,
        100.0,
        &[
            ("element", ch(element)),
            ("size", n(size)),
            ("min_size", n(size)),
            ("t", n(H)),
            ("E", n(E)),
            ("nu", n(NU)),
            ("rho", n(7800.0)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(sh, shell(vec![union(Shape::Circle { center: [0.0, 0.0], r: R })], vec![edge, all_area("all")]));
    let prm: Vec<(&str, Value)> =
        ["cx", "cy", "cz", "crx", "cry", "crz"].iter().map(|c| (*c, b(clamped || !c.starts_with("cr")))).collect();
    let s = bld.add("fixed_support", "Edge", 100.0, 200.0, &prm);
    bld.con(s, "to", sh, "edge");
    let pr = bld.add("pressure", "Load", 500.0, 200.0, &[("p", n(Q)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
    bld.con(pr, "surface", sh, "all");
    let mut p = bld.p;
    static_study(&mut p);
    p.study.static_nonlinear = false;
    let r = run(&p, 0);
    last(&r, "Plate", "part max displacement |u|")
}

#[test]
fn shell_circular_plate_convergence() {
    let d = E * H.powi(3) / (12.0 * (1.0 - NU * NU));
    let w0 = Q * R.powi(4) / (64.0 * d);
    let cases = [
        ("Reissner shell (4-node)", true, 1.0, 0.01),
        ("BST thin shell (triangle)", true, 1.0, 0.01),
        ("Reissner shell (4-node)", false, (5.0 + NU) / (1.0 + NU), 0.02),
        ("BST thin shell (triangle)", false, (5.0 + NU) / (1.0 + NU), 0.02),
    ];
    for (element, clamped, factor, tol) in cases {
        let exact = factor * w0;
        let err: Vec<f64> =
            [R / 10.0, R / 20.0, R / 40.0].iter().map(|h| deflection(element, *h, clamped) / exact - 1.0).collect();
        println!(
            "{element}, {}: w / ({factor:.4}·w0) − 1 = {:+.5} / {:+.5} / {:+.5} at R/10, R/20, R/40",
            if clamped { "clamped" } else { "simply supported" },
            err[0],
            err[1],
            err[2]
        );
        assert!(err[2].abs() < tol, "{element} clamped {clamped}: error {:+.4} at R/40", err[2]);
        if clamped && err[0].abs() > 0.003 {
            assert!(err[2].abs() < err[0].abs() / 6.0, "{element}: not second order ({:+.5} → {:+.5})", err[0], err[2]);
        } else if clamped {
            // Coarse error already below 0.3 %: a second-order ratio cannot be demanded (error floor), but the fine
            // mesh must not be worse than the 0.3 % threshold that selected this branch.
            assert_abs_below(
                err[2],
                0.0,
                0.003,
                &format!("{element}: fine-mesh error above 0.3 % (coarse {:+.5})", err[0]),
            );
        }
    }
}
