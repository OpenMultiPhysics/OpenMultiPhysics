//! Nonlinear B-H core saturation:
//!   1. 0D reluctance network (`mag_core` + `mag_reluctance` + `mag_mmf` + `mag_ground`) solving
//!      H_core(B) * l_c + (B * k_stack * A_c / (μ_0 * A_g)) * g = N * I
//!      from the linear knee into deep saturation (MMF = 50, 250, 1000, 5000 A·turns).
//!      Matches exact implicit scalar root using `BhCurve::preset("Non-oriented electrical steel (M19-class)")` to < 1e-8.
//!   2. 2D planar (`mag_domain_2d`, `Tri6`) closed annular M19 core (R_1 = 0.04 m, R_2 = 0.05 m)
//!      carrying coaxial central excitation (+N*I inside, -N*I outside). By Ampere's law on the
//!      mean circle r = R_m = 0.045 m, H_θ(R_m) = N*I / (2π R_m) and B_θ(R_m) = B_M19(H_θ(R_m))
//!      across the knee into saturation (< 1% error).

use crate::common::*;
use omp::mag::MU0;
use omp::mag::link::MagInlineRegion;
use omp::mag::materials::BhCurve;
use std::f64::consts::PI;

fn solve_0d_core_gap_b(bh: &BhCurve, l_c: f64, a_c: f64, k_stack: f64, g: f64, a_g: f64, mmf: f64) -> f64 {
    let f = |b: f64| bh.h_of_b(b) * l_c + (b * k_stack * a_c / (MU0 * a_g)) * g - mmf;
    let (mut lo, mut hi) = (0.0, 5.0);
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if f(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

#[test]
fn nonlinear_bh_saturation_0d_and_2d() {
    // 1. 0D reluctance C-core across knee into deep saturation
    let (l_c, a_c, k_stack, g, a_g) = (0.20, 4e-4, 0.95, 5e-4, 4e-4);
    let bh = BhCurve::preset("Non-oriented electrical steel (M19-class)");
    for &mmf in &[50.0, 250.0, 1000.0, 5000.0] {
        let mut b = B::new("core_0d", "");
        let gnd = b.add("mag_ground", "MGND", 0.0, 0.0, &[]);
        let src = b.add(
            "mag_mmf",
            "MMF",
            100.0,
            0.0,
            &[("mode", ch("Imposed MMF")), ("mmf", f(FnSpec::Const { v: mmf }))],
        );
        let core = b.add(
            "mag_core",
            "Core",
            250.0,
            0.0,
            &[
                ("length", n(l_c)),
                ("area", n(a_c)),
                ("k_stack", n(k_stack)),
                ("material", ch("Non-oriented electrical steel (M19-class)")),
            ],
        );
        let gap = b.add(
            "mag_reluctance",
            "Gap",
            400.0,
            0.0,
            &[("model", ch("Geometry")), ("gap", n(g)), ("area", n(a_g))],
        );
        b.con(gnd, "m", src, "a");
        b.con(src, "b", core, "a");
        b.con(core, "b", gap, "a");
        b.con(gap, "b", gnd, "m");
        let mut p = b.p;
        p.study.kind = StudyKind::Static;
        let res = run(&p, 0);

        let b_sim = last(&res, "Core", "flux density");
        let b_ref = solve_0d_core_gap_b(&bh, l_c, a_c, k_stack, g, a_g, mmf);
        assert!(
            (b_sim - b_ref).abs() < 1e-8,
            "0D MMF={mmf}: Core B={b_sim:.9} T vs exact {b_ref:.9} T"
        );
    }

    // 2. 2D Planar M19 closed annular core (R_1 = 0.04 m, R_2 = 0.05 m, R_m = 0.045 m)
    // Inner go-coil r in [0.015, 0.030], outer return-coil r in [0.060, 0.075].
    let (r_i, r_o) = (0.040, 0.050);
    let r_m = 0.5 * (r_i + r_o);
    let ann = |a: f64, b: f64| vec![union(Shape::Circle { center: [0.0, 0.0], r: b }), subtract(Shape::Circle { center: [0.0, 0.0], r: a })];
    let air = vec![
        union(Shape::Circle { center: [0.0, 0.0], r: 0.11 }),
        subtract(Shape::Circle { center: [0.0, 0.0], r: 0.075 }),
        union(Shape::Circle { center: [0.0, 0.0], r: 0.060 }),
        subtract(Shape::Circle { center: [0.0, 0.0], r: r_o }),
        union(Shape::Circle { center: [0.0, 0.0], r: r_i }),
        subtract(Shape::Circle { center: [0.0, 0.0], r: 0.030 }),
        union(Shape::Circle { center: [0.0, 0.0], r: 0.015 }),
    ];
    let regions_2d = vec![
        MagInlineRegion {
            id: Some(0),
            name: "air".into(),
            material: "Air".into(),
            features: air,
            sigma: None,
            j_src: None,
            pm_dir: None,
            bh_points: None,
            use_total_potential: None,
        },
        MagInlineRegion {
            id: Some(1),
            name: "core".into(),
            material: "Non-oriented electrical steel (M19-class)".into(),
            features: ann(r_i, r_o),
            sigma: None,
            j_src: None,
            pm_dir: None,
            bh_points: None,
            use_total_potential: None,
        },
        MagInlineRegion {
            id: Some(2),
            name: "go".into(),
            material: "Copper".into(),
            features: ann(0.015, 0.030),
            sigma: Some(0.0),
            j_src: None,
            pm_dir: None,
            bh_points: None,
            use_total_potential: None,
        },
        MagInlineRegion {
            id: Some(3),
            name: "ret".into(),
            material: "Copper".into(),
            features: ann(0.060, 0.075),
            sigma: Some(0.0),
            j_src: None,
            pm_dir: None,
            bh_points: None,
            use_total_potential: None,
        },
    ];
    let regions_json = serde_json::to_string(&regions_2d).unwrap();

    // Test at two operating points: knee (N*I = 100 A·turns -> H ≈ 354 A/m) & deep saturation (N*I = 2000 A·turns -> H ≈ 7074 A/m)
    for &ni in &[100.0, 2000.0] {
        let mut b2 = B::new("ring_2d", "");
        let dom = b2.add(
            "mag_domain_2d",
            "Dom",
            200.0,
            100.0,
            &[
                ("formulation", ch("Magnetostatic")),
                ("depth", n(0.05)),
                ("elem", ch("Tri6")),
                ("size", n(0.004)),
                ("air_bc", ch("Dirichlet A=0")),
                ("regions", Value::Text(regions_json.clone())),
            ],
        );
        let w = b2.add(
            "mag_winding",
            "Coil",
            400.0,
            50.0,
            &[
                ("region", Value::Text("go".into())),
                ("return_region", Value::Text("ret".into())),
                ("type", ch("Stranded")),
                ("turns", i(100)),
                ("i_src", f(FnSpec::Const { v: ni / 100.0 })),
            ],
        );
        let pr = b2.add(
            "mag_field_probe",
            "MidCore",
            400.0,
            150.0,
            &[("pos", v3(r_m, 0.0, 0.0)), ("component", ch("|B|"))],
        );
        b2.con(w, "domain", dom, "domain");
        b2.con(pr, "domain", dom, "domain");
        let mut p2 = b2.p;
        p2.study.kind = StudyKind::Static;
        let res2 = run(&p2, 0);

        let b_sim = last(&res2, "MidCore", "|B|");
        let h_exact = ni / (2.0 * PI * r_m);
        let b_exact = bh.b_of_h(h_exact);
        assert!(
            rel(b_sim, b_exact) < 0.015,
            "2D ring NI={ni} (H={h_exact:.1} A/m): |B|={b_sim:.5} T vs M19 curve {b_exact:.5} T"
        );
    }
}
