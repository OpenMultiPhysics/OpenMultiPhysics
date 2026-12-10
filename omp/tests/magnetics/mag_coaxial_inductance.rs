//! Coaxial cable external+internal inductance (2D planar `Tri6`) and long solenoid inductance
//! (2D axisymmetric `Tri6`):
//!   1. Concentric thin-wall coaxial conductors (inner shell r in [r1_in, r1_out] = [0.018, 0.020] m
//!      carrying +I, outer return shell r in [r2_in, r2_out] = [0.060, 0.062] m carrying -I, depth h = 1.0 m):
//!        L_ext = (μ_0 * h / (2π)) * ln(r2_in / r1_out) = 2e-7 * ln(3) = 2.19722e-7 H
//!      plus exact uniform-J annular internal inductances for the inner shell (I_enc ∝ r^2 - a^2)
//!      and outer return shell (I_enc ∝ b^2 - r^2), giving L_exact = 2.28604e-7 H, and W = 0.5 * L * I^2.
//!   2. Axisymmetric finite solenoid (r in [0.029, 0.031] m, R_mid = 0.03 m, t = 2 mm, h = 0.60 m,
//!      N = 200, I = 5 A): exact elliptic-integral Lorenz–Nagaoka coefficient K_N = 0.95880712 at
//!      2R/h = 0.1 via AGM complete elliptic integrals K(k), E(k), plus the exact finite-thickness
//!      Grover radial correction L = (μ_0 N^2 π / h) (K_N R_mid^2 - R_mid t / 3 + t^2 / 12), and
//!      exact energy relation W = 0.5 * L * I^2.
//! Tolerances: < 1.5% on L against analytic formulas (Tri6 polygonal discretization at size = 4 mm
//! on 2 mm coax shells and size = 15 mm with Kelvin far-field mapping on the axisymmetric solenoid),
//! < 1e-3 on stored energy self-consistency W vs 0.5 * L * I^2.

use crate::common::*;
use omp::mag::MU0;
use omp::mag::link::MagInlineRegion;
use std::f64::consts::PI;

/// Complete elliptic integrals `(K(k), E(k))` for parameter `m = k^2 in (0, 1)` via the
/// Arithmetic–Geometric Mean (Abramowitz & Stegun §17.6).
fn ellip_ke(k2: f64) -> (f64, f64) {
    let mut a = 1.0;
    let mut b = (1.0 - k2).sqrt();
    let mut c_sum = 0.5 * k2;
    let mut pow2 = 0.5;
    for _ in 0..32 {
        let c = 0.5 * (a - b);
        let a_next = 0.5 * (a + b);
        let b_next = (a * b).sqrt();
        pow2 *= 2.0;
        c_sum += pow2 * c * c;
        a = a_next;
        b = b_next;
        if c.abs() < 1e-16 {
            break;
        }
    }
    let k_val = PI / (2.0 * a);
    let e_val = k_val * (1.0 - c_sum);
    (k_val, e_val)
}

/// Exact Lorenz (1879) / Nagaoka (1909) finite-solenoid correction factor `K_N(D / h)`.
fn nagaoka_kn(d_over_h: f64) -> f64 {
    let k2 = d_over_h * d_over_h / (1.0 + d_over_h * d_over_h);
    let k = k2.sqrt();
    let kp = (1.0 - k2).sqrt();
    let (k_ell, e_ell) = ellip_ke(k2);
    (4.0 / (3.0 * PI * kp)) * ((kp * kp / k2) * (k_ell - e_ell) + e_ell - k)
}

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
    // Exact internal inductance of uniform-J concentric annuli r in [a, b]:
    // Inner shell (zero current for r < a, I_enc(r) = I (r^2 - a^2)/(b^2 - a^2)):
    //   L_int,in  = (μ_0 h / (2π)) * [ a^4 / (b^2 - a^2)^2 * ln(b/a) + (b^2 - 3a^2) / (4(b^2 - a^2)) ]
    // Outer return shell (+I enclosed for r < a, I_enc(r) = I (b^2 - r^2)/(b^2 - a^2)):
    //   L_int,out = (μ_0 h / (2π)) * [ b^4 / (b^2 - a^2)^2 * ln(b/a) + (a^2 - 3b^2) / (4(b^2 - a^2)) ]
    let lint_inner = |a: f64, b: f64| -> f64 {
        let d2 = b * b - a * a;
        MU0 * depth / (2.0 * PI) * (a.powi(4) / (d2 * d2) * (b / a).ln() + (b * b - 3.0 * a * a) / (4.0 * d2))
    };
    let lint_outer = |a: f64, b: f64| -> f64 {
        let d2 = b * b - a * a;
        MU0 * depth / (2.0 * PI) * (b.powi(4) / (d2 * d2) * (b / a).ln() + (a * a - 3.0 * b * b) / (4.0 * d2))
    };
    let l_exact_2d = l_ext + lint_inner(r1_in, r1_out) + lint_outer(r2_in, r2_out);
    assert!(
        rel(l_meas_2d, l_exact_2d) < 0.015,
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
    // Exact elliptic-integral Lorenz-Nagaoka factor for D/h = 2*r_mid/h = 0.1 (K_N = 0.95880712)
    // plus exact finite-thickness radial correction (-r_mid*t/3 + t^2/12).
    let d_over_h = 2.0 * r_mid / h;
    let k_n = nagaoka_kn(d_over_h);
    assert!((k_n - 0.95880712).abs() < 1e-6, "exact AGM Nagaoka K_N(0.1) = {k_n:.8}");
    let t_wall = r_b - r_a;
    let l_nagaoka = MU0 * (turns_ax as f64).powi(2) * PI / h
        * (k_n * r_mid * r_mid - r_mid * t_wall / 3.0 + t_wall * t_wall / 12.0);
    assert!(
        rel(l_ax, l_nagaoka) < 0.015,
        "Axi solenoid L: {l_ax:.6e} H vs exact Nagaoka+thickness {l_nagaoka:.6e} H"
    );
    assert!(
        rel(w_ax, 0.5 * l_ax * cur_ax * cur_ax) < 1e-3,
        "Axi energy W={w_ax:.6e} J vs 0.5 L I^2={:.6e} J",
        0.5 * l_ax * cur_ax * cur_ax
    );
}
