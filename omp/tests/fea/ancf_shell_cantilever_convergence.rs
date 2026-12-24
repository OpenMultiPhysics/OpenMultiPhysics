//! Mesh refinement of the ANCF shells 3423 (4 nodes) and 3833 (8 nodes): tip deflection of a clamped plate strip under
//! a line load on its free edge against the Timoshenko beam, δ = P·L³/(3 E I) + P·L/(κ G A), I = b t³/12, κ = 5/6
//! (ν = 0, so the plate and the beam stiffness agree and there is no anticlastic bending; Timoshenko and
//! Woinowsky-Krieger, Theory of Plates and Shells).
//!
//! Strip L = 1 m, b = 0.1 m, t = 10 mm, E = 2 GPa, P = 0.05 N: δ = 1.00006 mm (the shear part is 0.006 %; the deflection
//! is 0.1 % of L, so the geometric nonlinearity of the static solve is below 1e-6). Element sizes 0.2, 0.1 and 0.05 m
//! (5 × 1, 10 × 1 and 20 × 2 elements).
//!
//! Expected order: 2 (bilinear interpolation of the 4-node shell; the 8-node shell did slightly better). The runs gave
//! the errors −1.001 / −0.251 / −0.063 % for 3423 (orders 2.0 and 2.0) and −0.976 / −0.227 / −0.045 % for 3833
//! (orders 2.1 and 2.3). The test requires 1.8, so a locking mode (an element that stops converging at a few percent)
//! or a lost integration point (order falling to 1 or 0) is caught. The finest meshes must be within 0.15 % of the beam
//! (observed 0.06 % and 0.05 %).

use crate::common::*;

const L: f64 = 1.0;
const BW: f64 = 0.1;
const T: f64 = 0.01;
const E: f64 = 2e9;
const P: f64 = 0.05;

/// Tip deflection (downwards positive) of the strip meshed with elements of `size`.
fn tip_deflection(element: &str, size: f64) -> f64 {
    let mut bld = B::new("strip", "");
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
            ("nu", n(0.0)),
            ("rho", n(1000.0)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(
        sh,
        shell(
            vec![union(Shape::Rect { center: [0.5 * L, 0.5 * BW], size: [L, BW], angle: 0.0 })],
            vec![plane_area("root", [0.0; 3], [1.0, 0.0, 0.0]), plane_area("tip", [L, 0.0, 0.0], [1.0, 0.0, 0.0])],
        ),
    );
    bld.fix(sh, "root", 100.0, 100.0);
    let fz = bld.add("force", "TipLoad", 500.0, 100.0, &[("dir", v3(0.0, 0.0, -P))]);
    bld.con(fz, "to", sh, "tip");
    let mut pr = bld.p;
    static_study(&mut pr);
    let r = run(&pr, 0);
    -last(&r, "Plate", "tip mean displacement z")
}

#[test]
fn ancf_shell_cantilever_convergence() {
    let i_ = BW * T.powi(3) / 12.0;
    let g = E / 2.0;
    let exact = P * L.powi(3) / (3.0 * E * i_) + P * L / (5.0 / 6.0 * g * BW * T);
    for element in ["ANCF shell 3423 (4-node)", "ANCF shell 3833 (8-node)"] {
        let err: Vec<f64> = [0.2, 0.1, 0.05].iter().map(|h| tip_deflection(element, *h) / exact - 1.0).collect();
        let p01 = (err[0] / err[1]).abs().log2();
        let p12 = (err[1] / err[2]).abs().log2();
        println!(
            "{element}: δ / Timoshenko − 1 = {:+.5} / {:+.5} / {:+.5} at size 0.2 / 0.1 / 0.05, observed order {p01:.2} and {p12:.2}",
            err[0], err[1], err[2]
        );
        assert!(
            err[1].abs() < err[0].abs() && err[2].abs() < err[1].abs(),
            "{element}: error not decreasing ({err:?})"
        );
        assert!(p01 >= 1.8 && p12 >= 1.8, "{element}: observed order {p01:.2} / {p12:.2} below 1.8 (errors {err:?})");
        assert_abs_below(err[2], 0.0, 1.5e-3, &format!("{element}: error at the finest mesh"));
    }
}
