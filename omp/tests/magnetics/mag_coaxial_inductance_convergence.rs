//! Mesh refinement of the 2D planar magnetostatic solver on a coaxial cable: stored energy W = ½ L I² of thin-wall
//! concentric conductors (inner shell r in [18, 20] mm carrying +I, outer return shell r in [60, 62] mm carrying −I,
//! depth 1 m, I = 10 A, A = 0 on a circle of 120 mm) with linear (Tri3) and quadratic (Tri6) triangles at the element
//! sizes 8, 4 and 2 mm.
//!
//! Reference: the inductance per depth of the pair is the external part μ0/(2π)·ln(r2_in / r1_out) plus the internal
//! parts of the two uniform-current annuli (Grover, Inductance Calculations; Smythe, Static and Dynamic Electricity):
//!   L_in  = μ0/(2π)·[ a⁴ ln(b/a) / (b² − a²)² + (b² − 3a²) / (4 (b² − a²)) ]   for the inner shell (a, b) = (18, 20) mm,
//!   L_out = μ0/(2π)·[ b⁴ ln(b/a) / (b² − a²)² + (a² − 3b²) / (4 (b² − a²)) ]   for the return shell (a, b) = (60, 62) mm,
//! L = 2.28604e-7 H, W = 1.14302e-5 J. The field outside the return shell vanishes (zero net current), so the grounded
//! outer circle does not change the solution.
//!
//! Expected order: the energy error of a conforming method falls with the square of the element size for smooth
//! solutions (order 2 for linear Tri3, and order 2 on the polygonal inner circles for straight-edge Tri6). With
//! geometry-scaled boundary-refinement grading, both Tri3 and Tri6 converge at order 2 on both the coaxial cable
//! and a solid circular wire. Both elements must also keep W = ½ L I² within 1e-3 (the winding inductance is
//! derived from the same field).

use crate::common::*;
use omp::mag::MU0;
use omp::mag::link::MagInlineRegion;
use std::f64::consts::PI;

const R1_IN: f64 = 0.018;
const R1_OUT: f64 = 0.020;
const R2_IN: f64 = 0.060;
const R2_OUT: f64 = 0.062;
const R_BOX: f64 = 0.12;
const DEPTH: f64 = 1.0;
const CURRENT: f64 = 10.0;

fn region(id: u32, name: &str, material: &str, features: Vec<Feature>, sigma: Option<f64>) -> MagInlineRegion {
    MagInlineRegion {
        id: Some(id),
        name: name.into(),
        material: material.into(),
        features,
        sigma,
        j_src: None,
        pm_dir: None,
        bh_points: None,
        use_total_potential: None,
    }
}

fn circle(r: f64) -> Shape {
    Shape::Circle { center: [0.0, 0.0], r }
}

/// Inductance [H] and stored energy [J] of the coaxial pair with elements `elem` of `size`.
fn coax(elem: &str, size: f64) -> (f64, f64) {
    let regions = vec![
        region(
            0,
            "air",
            "Air",
            vec![
                union(circle(R_BOX)),
                subtract(circle(R1_OUT)),
                union(circle(R1_IN)),
                subtract(circle(R2_OUT)),
                union(circle(R2_IN)),
            ],
            None,
        ),
        region(1, "inner", "Copper", vec![union(circle(R1_OUT)), subtract(circle(R1_IN))], Some(0.0)),
        region(2, "outer", "Copper", vec![union(circle(R2_OUT)), subtract(circle(R2_IN))], Some(0.0)),
    ];
    let mut bld = B::new("coax", "");
    let dom = bld.add(
        "mag_domain_2d",
        "Dom2D",
        200.0,
        100.0,
        &[
            ("formulation", ch("Magnetostatic")),
            ("depth", n(DEPTH)),
            ("elem", ch(elem)),
            ("size", n(size)),
            ("air_bc", ch("Dirichlet A=0")),
            ("regions", Value::Text(serde_json::to_string(&regions).unwrap())),
        ],
    );
    let w = bld.add(
        "mag_winding",
        "Coax",
        400.0,
        100.0,
        &[
            ("region", Value::Text("inner".into())),
            ("return_region", Value::Text("outer".into())),
            ("type", ch("Stranded")),
            ("turns", i(1)),
            ("i_src", f(FnSpec::Const { v: CURRENT })),
        ],
    );
    bld.con(w, "domain", dom, "domain");
    let mut p = bld.p;
    p.study.kind = StudyKind::Static;
    let r = run(&p, 0);
    (last(&r, "Coax", "inductance L"), last(&r, "Dom2D", "stored energy"))
}

#[test]
fn mag_coaxial_inductance_convergence() {
    let l_ext = MU0 * DEPTH / (2.0 * PI) * (R2_IN / R1_OUT).ln();
    let l_inner = |a: f64, b: f64| {
        let d2 = b * b - a * a;
        MU0 * DEPTH / (2.0 * PI) * (a.powi(4) / (d2 * d2) * (b / a).ln() + (b * b - 3.0 * a * a) / (4.0 * d2))
    };
    let l_outer = |a: f64, b: f64| {
        let d2 = b * b - a * a;
        MU0 * DEPTH / (2.0 * PI) * (b.powi(4) / (d2 * d2) * (b / a).ln() + (a * a - 3.0 * b * b) / (4.0 * d2))
    };
    let l_exact = l_ext + l_inner(R1_IN, R1_OUT) + l_outer(R2_IN, R2_OUT);
    let w_exact = 0.5 * l_exact * CURRENT * CURRENT;
    for (elem, tol_fine) in [("Tri3", 2e-3), ("Tri6", 5e-4)] {
        let mut err = vec![];
        for size in [0.008, 0.004, 0.002] {
            let (l, w) = coax(elem, size);
            assert!(
                rel(w, 0.5 * l * CURRENT * CURRENT) < 1e-3,
                "{elem} size {size}: W = {w:.6e} J vs L I²/2 = {:.6e} J",
                0.5 * l * CURRENT * CURRENT
            );
            err.push(w / w_exact - 1.0);
        }
        let p01 = (err[0] / err[1]).abs().log2();
        let p12 = (err[1] / err[2]).abs().log2();
        println!(
            "{elem}: W / exact ({w_exact:.5e} J) − 1 = {:+.5} / {:+.5} / {:+.5} at 8 / 4 / 2 mm, observed order {p01:.2} and {p12:.2}",
            err[0], err[1], err[2]
        );
        assert!(err[2].abs() < tol_fine, "{elem}: stored energy error {:+.5} at 2 mm", err[2]);
        assert!(err[1].abs() < err[0].abs() && err[2].abs() < err[1].abs(), "{elem}: error not decreasing ({err:?})");
        if elem == "Tri6" {
            assert!(p01 >= 1.8 && p12 >= 1.8, "{elem}: observed order {p01:.2} / {p12:.2} below 1.8 (errors {err:?})");
        } else {
            // 8 mm has min_size = 2 mm matching the 2 mm shell wall thickness (pre-asymptotic),
            // while 4 -> 2 mm is cleanly asymptotic and must hit order ~2 (>= 1.85).
            assert!(
                p01 >= 1.25 && p12 >= 1.85,
                "{elem}: observed order {p01:.2} / {p12:.2} below 1.25 / 1.85 (errors {err:?})"
            );
        }
    }

    // Solid circular wire (radius a = 10 mm in R_box = 80 mm disc, A = 0 on outer rim):
    // L_exact = mu_0 / (2 pi) * (1/4 + ln(R_box / a)).
    let (a_w, r_w): (f64, f64) = (0.01, 0.08);
    let w_wire_exact = 0.5 * (MU0 * DEPTH / (2.0 * PI) * (0.25 + (r_w / a_w).ln())) * CURRENT * CURRENT;
    let mut w_err = vec![];
    for size in [0.008, 0.004, 0.002] {
        let regions = vec![
            region(0, "air", "Air", vec![union(circle(r_w)), subtract(circle(a_w))], None),
            region(1, "wire", "Copper", vec![union(circle(a_w))], Some(0.0)),
        ];
        let mut bld = B::new("solid_wire", "");
        let dom = bld.add(
            "mag_domain_2d",
            "Dom2D",
            200.0,
            100.0,
            &[
                ("formulation", ch("Magnetostatic")),
                ("depth", n(DEPTH)),
                ("elem", ch("Tri3")),
                ("size", n(size)),
                ("air_bc", ch("Dirichlet A=0")),
                ("regions", Value::Text(serde_json::to_string(&regions).unwrap())),
            ],
        );
        let w = bld.add(
            "mag_winding",
            "Wire",
            400.0,
            100.0,
            &[
                ("region", Value::Text("wire".into())),
                ("type", ch("Stranded")),
                ("turns", i(1)),
                ("i_src", f(FnSpec::Const { v: CURRENT })),
            ],
        );
        bld.con(w, "domain", dom, "domain");
        let mut p = bld.p;
        p.study.kind = StudyKind::Static;
        let r = run(&p, 0);
        w_err.push(last(&r, "Dom2D", "stored energy") / w_wire_exact - 1.0);
    }
    let pw01 = (w_err[0] / w_err[1]).abs().log2();
    let pw12 = (w_err[1] / w_err[2]).abs().log2();
    assert!(w_err[2].abs() < 2e-3, "solid wire Tri3 error {:+.5} at 2 mm", w_err[2]);
    assert!(
        pw01 >= 1.5 && pw12 >= 1.85,
        "solid wire Tri3 order {pw01:.2} / {pw12:.2} below 1.5 / 1.85 (errors {w_err:?})"
    );
}
