//! Linear buckling of a simply supported square plate under uniaxial compression: the critical stress is
//! σ_cr = k π² D / (b² t) with k = 4 for the square (the half-wave number m = 1 along the load; Timoshenko and Gere,
//! Theory of Elastic Stability, section 9.2), D = E t³ / (12 (1 − ν²)), i.e. the total end force P_cr = k π² D / b.
//!
//! Plate a = b = 0.5 m, t = 5 mm (b / t = 100), E = 200 GPa, ν = 0.3: D = 2289.4 N·m, P_cr = 180.76 kN. All four edges
//! hold the out-of-plane displacement (rotations free: simple support); the edge x = 0 is held in x (uniform in-plane
//! reaction), the load edge x = a carries 1 kN in −x split equally between its nodes, and two midline nodes hold y
//! against the rigid-body motion (they do not restrain the Poisson expansion, which is antisymmetric about the midline).
//! The buckling study returns the load factor P_cr / 1 kN = 180.76.
//!
//! Expected order: 2 for the Reissner quadrilaterals (4 nodes): +4.15 / +1.40 / +0.347 % at element sizes 50, 25 and
//! 12.5 mm (orders 1.57 and 2.01, the first pair is before the asymptotic range). The BST triangles gave −0.60 /
//! +0.38 / +0.35 %: they reach the same level, but triangle orientation makes their sequence irregular, so only the
//! finest value is held. Tolerance 1 % at 12.5 mm (observed 0.35 %: the load is applied as equal nodal forces, which
//! differs from the uniform edge stress by the corner nodes, 1/80 of the load).

use crate::common::*;

const A: f64 = 0.5;
const T: f64 = 0.005;
const E: f64 = 2e11;
const NU: f64 = 0.3;
const P: f64 = 1000.0;

/// Lowest buckling load factor of the plate.
fn load_factor(element: &str, size: f64) -> f64 {
    let mut bld = B::new("plate", "");
    let sh = bld.add(
        "fe_shell",
        "Plate",
        300.0,
        100.0,
        &[
            ("element", ch(element)),
            ("size", n(size)),
            ("min_size", n(size)),
            ("t", n(T)),
            ("E", n(E)),
            ("nu", n(NU)),
            ("rho", n(7800.0)),
            ("gravity", b(false)),
        ],
    );
    let areas = vec![
        plane_area("x0", [0.0; 3], [1.0, 0.0, 0.0]),
        plane_area("x1", [A, 0.0, 0.0], [1.0, 0.0, 0.0]),
        plane_area("y0", [0.0; 3], [0.0, 1.0, 0.0]),
        plane_area("y1", [0.0, A, 0.0], [0.0, 1.0, 0.0]),
        near_area("m0", [0.0, 0.5 * A, 0.0]),
        near_area("m1", [A, 0.5 * A, 0.0]),
    ];
    bld.set_fe(sh, shell(vec![union(Shape::Rect { center: [0.5 * A, 0.5 * A], size: [A, A], angle: 0.0 })], areas));
    for (k, (name, area, held)) in [
        ("Edge x0", "x0", vec!["cx", "cz"]),
        ("Edge x1", "x1", vec!["cz"]),
        ("Edge y0", "y0", vec!["cz"]),
        ("Edge y1", "y1", vec!["cz"]),
        ("Pin m0", "m0", vec!["cy"]),
        ("Pin m1", "m1", vec!["cy"]),
    ]
    .into_iter()
    .enumerate()
    {
        let prm: Vec<(&str, Value)> =
            ["cx", "cy", "cz", "crx", "cry", "crz"].iter().map(|c| (*c, b(held.contains(c)))).collect();
        let sp = bld.add("fixed_support", name, 100.0, 100.0 + 60.0 * k as f32, &prm);
        bld.con(sp, "to", sh, area);
    }
    let ld = bld.add("force", "Load", 500.0, 100.0, &[("dir", v3(-P, 0.0, 0.0)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
    bld.con(ld, "to", sh, "x1");
    let mut p = bld.p;
    p.study.kind = StudyKind::Buckling;
    p.study.gravity = [0.0; 3];
    p.study.n_modes = 3;
    let r = run(&p, 0);
    r.modes[0].freq
}

#[test]
fn buckling_simply_supported_plate() {
    let d = E * T.powi(3) / (12.0 * (1.0 - NU * NU));
    let exact = 4.0 * std::f64::consts::PI.powi(2) * d / A / P;
    let err: Vec<f64> =
        [0.05, 0.025, 0.0125].iter().map(|h| load_factor("Reissner shell (4-node)", *h) / exact - 1.0).collect();
    let p12 = (err[1] / err[2]).abs().log2();
    println!(
        "Reissner: load factor / {exact:.3} − 1 = {:+.5} / {:+.5} / {:+.5} at 50 / 25 / 12.5 mm, last observed order {p12:.2}",
        err[0], err[1], err[2]
    );
    assert!(err[1].abs() < err[0].abs() && err[2].abs() < err[1].abs(), "Reissner: error not decreasing ({err:?})");
    assert!(p12 >= 1.8, "Reissner: observed order {p12:.2} below 1.8 (errors {err:?})");
    assert!(err[2].abs() < 0.01, "Reissner: load factor error {:+.5} at 12.5 mm", err[2]);
    let bst = load_factor("BST thin shell (triangle)", 0.0125) / exact - 1.0;
    println!("BST: load factor / {exact:.3} − 1 = {bst:+.5} at 12.5 mm");
    assert!(bst.abs() < 0.01, "BST: load factor error {bst:+.5} at 12.5 mm");
}
