//! Supports of BST thin shells (linear static, element size 0.02 m, h = 2 mm, ν = 0.3 unless noted, small loads so
//! that the geometrically nonlinear element forces used for the reactions stay linear), against
//! Kirchhoff plate theory (Timoshenko & Woinowsky-Krieger), D = E·h³/(12(1 − ν²)):
//! - simply supported square plate (a = 0.5 m, one support on all four edges) under a uniform pressure: the
//!   support reaction balances the applied load (the share of the pressure on the edge nodes included);
//! - square plate clamped on its four edges (a fixed support with fixed rotations clamps the BST edges):
//!   centre deflection 0.00126·q·a⁴/D;
//! - circular plate (radius 0.2 m, element size R/40) clamped along its edge: centre deflection q·R⁴/(64·D).
//!   The boundary nodes of the triangle mesh lie on the circle (the convergence at R/10 … R/40 is checked in
//!   `shell_circular_plate_convergence`); on the earlier mesh with nodes up to 0.4 element sizes off the circle
//!   the error was 1.18 / 1.11 / 1.06 / 1.03 × at R/5 / R/10 / R/20 / R/40 (first order);
//! - cantilever strip (L = 0.5 m, b = 0.1 m, ν = 0) clamped at one end with a tip load P: δ = P·L³/(3·D·b).

mod common;
use common::*;

const H: f64 = 0.002;
const E: f64 = 2.1e11;

fn plate_stiffness(nu: f64) -> f64 {
    E * H.powi(3) / (12.0 * (1.0 - nu * nu))
}

fn bst(bld: &mut B, nu: f64, size: f64) -> u32 {
    bld.add("fe_shell", "Plate", 300.0, 100.0, &[("element", ch("BST thin shell (triangle)")), ("size", n(size)), ("min_size", n(size)), ("t", n(H)), ("E", n(E)), ("nu", n(nu)), ("rho", n(7800.0)), ("gravity", b(false))])
}

/// Square plate a × a under the pressure q, one fixed support (rotations fixed: clamped) on all edges.
fn square_plate(a: f64, q: f64, clamped: bool) -> CaseResult {
    let mut bld = B::new("plate", "");
    let sh = bst(&mut bld, 0.3, 0.02);
    let edges = fe::Area {
        name: "edges".into(),
        sel: vec![
            fe::Selector::Plane { point: [0.0; 3], normal: [1.0, 0.0, 0.0], tol: 1e-6 },
            fe::Selector::Plane { point: [a, 0.0, 0.0], normal: [1.0, 0.0, 0.0], tol: 1e-6 },
            fe::Selector::Plane { point: [0.0; 3], normal: [0.0, 1.0, 0.0], tol: 1e-6 },
            fe::Selector::Plane { point: [0.0, a, 0.0], normal: [0.0, 1.0, 0.0], tol: 1e-6 },
        ],
        surface_only: true,
    };
    bld.set_fe(sh, shell(vec![union(Shape::Rect { center: [0.5 * a, 0.5 * a], size: [a, a], angle: 0.0 })], vec![edges, all_area("surface")]));
    let prm: Vec<(&str, Value)> = ["cx", "cy", "cz", "crx", "cry", "crz"].iter().map(|c| (*c, b(clamped || !c.starts_with("cr")))).collect();
    let s = bld.add("fixed_support", "Support", 100.0, 100.0, &prm);
    bld.con(s, "to", sh, "edges");
    let pr = bld.add("pressure", "Load", 500.0, 100.0, &[("p", n(q)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
    bld.con(pr, "surface", sh, "surface");
    let mut p = bld.p;
    static_study(&mut p);
    p.study.static_nonlinear = false;
    run(&p, 0)
}

#[test]
fn bst_support_reaction_balances_load() {
    // small load: the reaction is evaluated from the (geometrically nonlinear) element forces
    let (a, q) = (0.5, 0.02);
    let r = square_plate(a, q, false);
    let load = last(&r, "Load", "resultant force z");
    let reaction = last(&r, "Support", "reaction Fz");
    println!("load {load:.9e} N, reaction {reaction:.9e} N");
    assert!(rel(load, -q * a * a) < 1e-9, "applied load {load}");
    assert!((reaction + load).abs() < 1e-6 * load.abs(), "reaction {reaction:.9e} vs load {load:.9e}");
}

#[test]
fn bst_clamped_square_plate() {
    let (a, q) = (0.5, 0.02);
    let r = square_plate(a, q, true);
    let exact = 0.00126 * q * a.powi(4) / plate_stiffness(0.3);
    let w = last(&r, "Plate", "part max displacement |u|");
    println!("clamped square plate: w = {w:.6e} ({:.4}× plate theory)", w / exact);
    assert!(rel(w, exact) < 0.03, "{w:.6e} vs {exact:.6e}");
    let reaction = last(&r, "Support", "reaction Fz");
    assert!(rel(reaction, q * a * a) < 1e-6, "reaction {reaction:.9e}");
}

#[test]
fn bst_clamped_circular_plate() {
    let (ra, q, size) = (0.2f64, 0.02f64, 0.005f64);
    let ring: Vec<[f64; 3]> = (0..720).map(|k| {
        let t = (k as f64 * 0.5).to_radians();
        [ra * t.cos(), ra * t.sin(), 0.0]
    }).collect();
    let edge = fe::Area { name: "edge".into(), sel: vec![fe::Selector::Paint { pts: ring, radius: 0.45 * size }], surface_only: true };
    let mut bld = B::new("circular plate", "");
    let sh = bst(&mut bld, 0.3, size);
    bld.set_fe(sh, shell(vec![union(Shape::Circle { center: [0.0, 0.0], r: ra })], vec![edge, all_area("all")]));
    bld.fix(sh, "edge", 100.0, 200.0);
    let pr = bld.add("pressure", "Load", 500.0, 200.0, &[("p", n(q)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
    bld.con(pr, "surface", sh, "all");
    let mut p = bld.p;
    static_study(&mut p);
    p.study.static_nonlinear = false;
    let r = run(&p, 0);
    let exact = q * ra.powi(4) / (64.0 * plate_stiffness(0.3));
    let w = last(&r, "Plate", "part max displacement |u|");
    println!("clamped circular plate: w = {w:.6e} ({:.4}× plate theory)", w / exact);
    assert!(rel(w, exact) < 0.015, "{w:.6e} vs {exact:.6e}");
}

#[test]
fn bst_cantilever_strip() {
    let (l, bw, pz) = (0.5f64, 0.1f64, 0.01f64);
    let mut bld = B::new("strip", "");
    let sh = bst(&mut bld, 0.0, 0.02);
    bld.set_fe(sh, shell(vec![union(Shape::Rect { center: [0.5 * l, 0.5 * bw], size: [l, bw], angle: 0.0 })], vec![plane_area("root", [0.0; 3], [1.0, 0.0, 0.0]), plane_area("tip", [l, 0.0, 0.0], [1.0, 0.0, 0.0])]));
    bld.fix(sh, "root", 100.0, 100.0);
    let fz = bld.add("force", "TipLoad", 500.0, 100.0, &[("dir", v3(0.0, 0.0, -pz))]);
    bld.con(fz, "to", sh, "tip");
    let mut p = bld.p;
    static_study(&mut p);
    p.study.static_nonlinear = false;
    let r = run(&p, 0);
    let exact = pz * l.powi(3) / (3.0 * plate_stiffness(0.0) * bw);
    let z = -last(&r, "Plate", "tip mean displacement z");
    println!("cantilever strip: tip deflection {z:.6e} ({:.4}× beam theory)", z / exact);
    assert!(rel(z, exact) < 0.03, "{z:.6e} vs {exact:.6e}");
}
