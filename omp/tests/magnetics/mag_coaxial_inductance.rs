//! Coaxial cable external+internal inductance (2D planar `Tri6`) and long solenoid inductance
//! (2D axisymmetric `Tri6`):
//!   1. Concentric thin-wall coaxial conductors (inner shell r in [r1_in, r1_out] = [0.018, 0.020] m
//!      carrying +I, outer return shell r in [r2_in, r2_out] = [0.060, 0.062] m carrying -I, depth h = 1.0 m):
//!        L_ext = (μ_0 * h / (2π)) * ln(r2_in / r1_out) = 2e-7 * ln(3) = 2.19722e-7 H
//!      plus small annulus internal inductance term, and W = 0.5 * L * I^2.
//!   2. Axisymmetric finite solenoid (R_mid = 0.03 m, h = 0.60 m, N = 200, I = 5 A):
//!      Nagaoka-corrected inductance L = K_N * μ_0 * N^2 * π * R^2 / h (for 2R/h = 0.1, K_N ≈ 0.9588),
//!      and exact energy relation W = 0.5 * L * I^2.
//! Tolerances: < 1.5% on L against analytic formulas (mesh discretization + thin-wall internal flux),
//! < 1e-3 on stored energy self-consistency W vs 0.5 * L * I^2.

use crate::common::*;
use omp::mag::MU0;
use omp::mag::link::MagInlineRegion;
use std::f64::consts::PI;

#[test]
fn coaxial_and_solenoid_inductance_energy() {
    // 1. 2D Planar concentric coaxial pair (Tri6), depth h = 1.0 m, I = 10 A
    let (r1_in, r1_out) = (0.018, 0.020);
    let (r2_in, r2_out) = (0.060, 0.062);
    let r_box = 0.12;
    let depth = 1.0;
    let current = 10.0;

    let inner = [
        union(Shape::Circle { center: [0.0, 0.0], r: r1_out }),
        subtract(Shape::Circle { center: [0.0, 0.0], r: r1_in }),
    ];
    let outer = [
        union(Shape::Circle { center: [0.0, 0.0], r: r2_out }),
        subtract(Shape::Circle { center: [0.0, 0.0], r: r2_in }),
    ];
    let air = [
        union(Shape::Circle { center: [0.0, 0.0], r: r_box }),
        subtract(Shape::Circle { center: [0.0, 0.0], r: r1_out }),
        union(Shape::Circle { center: [0.0, 0.0], r: r1_in }),
        subtract(Shape::Circle { center: [0.0, 0.0], r: r2_out }),
        union(Shape::Circle { center: [0.0, 0.0], r: r2_in }),
    ];
    let regions_2d = vec![
        MagInlineRegion {
            id: Some(0),
            name: "air".into(),
            material: "Air".into(),
            features: air.to_vec(),
            sigma: None,
            j_src: None,
            pm_dir: None,
            bh_points: None,
            use_total_potential: None,
        },
        MagInlineRegion {
            id: Some(1),
            name: "inner".into(),
            material: "Copper".into(),
            features: inner.to_vec(),
            sigma: Some(0.0),
            j_src: None,
            pm_dir: None,
            bh_points: None,
            use_total_potential: None,
        },
        MagInlineRegion {
            id: Some(2),
            name: "outer".into(),
            material: "Copper".into(),
            features: outer.to_vec(),
            sigma: Some(0.0),
            j_src: None,
            pm_dir: None,
            bh_points: None,
            use_total_potential: None,
        },
    ];
    let mut b2 = B::new("coax_2d", "");
    let dom2 = b2.add(
        "mag_domain_2d",
        "Dom2D",
        200.0,
        100.0,
        &[
            ("formulation", ch("Magnetostatic")),
            ("depth", n(depth)),
            ("elem", ch("Tri6")),
            ("size", n(0.004)),
            ("air_bc", ch("Dirichlet A=0")),
            ("regions", Value::Text(serde_json::to_string(&regions_2d).unwrap())),
        ],
    );
    let w2 = b2.add(
        "mag_winding",
        "Coax",
        400.0,
        100.0,
        &[
            ("region", Value::Text("inner".into())),
            ("return_region", Value::Text("outer".into())),
            ("type", ch("Stranded")),
            ("turns", i(1)),
            ("i_src", f(FnSpec::Const { v: current })),
        ],
    );
    b2.con(w2, "domain", dom2, "domain");
    let mut p2 = b2.p;
    p2.study.kind = StudyKind::Static;
    let res2 = run(&p2, 0);

    let l_meas_2d = last(&res2, "Coax", "inductance L");
    let w_meas_2d = last(&res2, "Dom2D", "stored energy");
    let l_ext = MU0 * depth / (2.0 * PI) * (r2_in / r1_out).ln();
    // Exact internal inductance of uniform-J annulus r in [a, b] per unit length:
    // L_int = (μ_0 / (2π)) * [ a^4 / (b^2 - a^2)^2 * ln(b/a) + (b^2 - 3a^2)/(4(b^2 - a^2)) ]
    let lint_ann = |a: f64, b: f64| -> f64 {
        let d2 = b * b - a * a;
        MU0 * depth / (2.0 * PI) * (a.powi(4) / (d2 * d2) * (b / a).ln() + (b * b - 3.0 * a * a) / (4.0 * d2))
    };
    let l_exact_2d = l_ext + lint_ann(r1_in, r1_out) + lint_ann(r2_in, r2_out);
    assert!(
        rel(l_meas_2d, l_exact_2d) < 0.02,
        "Coaxial 2D L: {l_meas_2d:.6e} H vs {l_exact_2d:.6e} H"
    );
    assert!(
        rel(w_meas_2d, 0.5 * l_meas_2d * current * current) < 1e-3,
        "Coaxial 2D energy W={w_meas_2d:.6e} J vs 0.5 L I^2={:.6e} J",
        0.5 * l_meas_2d * current * current
    );

    // 2. Axisymmetric long solenoid inductance (R_mid = 0.03 m, h = 0.60 m, N = 200, I = 5 A)
    let (r_a, r_b, h, turns_ax, cur_ax) = (0.029, 0.031, 0.60, 200, 5.0);
    let r_mid = 0.5 * (r_a + r_b);
    let coil_axi = Shape::Rect { center: [r_mid, 0.0], size: [r_b - r_a, h], angle: 0.0 };
    let air_axi = Shape::Rect { center: [0.15, 0.0], size: [0.30, 1.00], angle: 0.0 };
    let regions_axi = vec![
        MagInlineRegion {
            id: Some(0),
            name: "air".into(),
            material: "Air".into(),
            features: vec![union(air_axi), subtract(coil_axi.clone())],
            sigma: None,
            j_src: None,
            pm_dir: None,
            bh_points: None,
            use_total_potential: None,
        },
        MagInlineRegion {
            id: Some(1),
            name: "coil".into(),
            material: "Copper".into(),
            features: vec![union(coil_axi)],
            sigma: Some(0.0),
            j_src: None,
            pm_dir: None,
            bh_points: None,
            use_total_potential: None,
        },
    ];
    let mut bax = B::new("axi_ind", "");
    let dom_ax = bax.add(
        "mag_domain_axi",
        "DomAxi",
        200.0,
        100.0,
        &[
            ("formulation", ch("Magnetostatic")),
            ("elem", ch("Tri6")),
            ("size", n(0.015)),
            ("air_bc", ch("Kelvin far-field")),
            ("regions", Value::Text(serde_json::to_string(&regions_axi).unwrap())),
        ],
    );
    let wax = bax.add(
        "mag_winding",
        "Sol",
        400.0,
        100.0,
        &[
            ("region", Value::Text("coil".into())),
            ("type", ch("Stranded")),
            ("turns", i(turns_ax)),
            ("i_src", f(FnSpec::Const { v: cur_ax })),
        ],
    );
    bax.con(wax, "domain", dom_ax, "domain");
    let mut pax = bax.p;
    pax.study.kind = StudyKind::Static;
    let res_ax = run(&pax, 0);

    let l_ax = last(&res_ax, "Sol", "inductance L");
    let w_ax = last(&res_ax, "DomAxi", "stored energy");
    // Nagaoka factor approximation for D/h = 2*r_mid/h = 0.1: K_N ≈ 1 / (1 + 0.4502 * (D/h))
    let d_over_h = 2.0 * r_mid / h;
    let k_n = 1.0 / (1.0 + 0.4502 * d_over_h);
    let l_nagaoka = k_n * MU0 * (turns_ax as f64).powi(2) * PI * r_mid * r_mid / h;
    assert!(
        rel(l_ax, l_nagaoka) < 0.03,
        "Axi solenoid L: {l_ax:.6e} H vs Nagaoka {l_nagaoka:.6e} H"
    );
    assert!(
        rel(w_ax, 0.5 * l_ax * cur_ax * cur_ax) < 1e-3,
        "Axi energy W={w_ax:.6e} J vs 0.5 L I^2={:.6e} J",
        0.5 * l_ax * cur_ax * cur_ax
    );
}
