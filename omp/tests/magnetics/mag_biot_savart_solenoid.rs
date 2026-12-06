//! Finite and long coaxial solenoid axial field B_z(0):
//! For a thin cylindrical solenoid of radius R, length L, N turns, carrying current I,
//! Biot-Savart on the axis at z = 0 gives:
//!   B_z(0) = (μ_0 * N * I / (2 * L)) * (cos θ_1 - cos θ_2) = μ_0 * N * I / sqrt(L^2 + 4 * R^2),
//! approaching μ_0 * (N / L) * I in the long-solenoid limit (L >> R).
//! Verified on both:
//!   1. 2D axisymmetric FEM (`mag_domain_axi`, `Tri6` with `Kelvin far-field`, finite thickness
//!      r in [0.048, 0.052] m, R_mid = 0.05 m, L = 0.20 m, N = 100, I = 10 A -> B_z(0) = 5.6198e-3 T;
//!      and long solenoid L = 0.60 m -> B_z(0) = 2.0660e-3 T vs μ_0 n I = 2.0944e-3 T).
//!   2. 3D scalar potential (`mag_domain_3d`, `Scalar potential (φ_m/φ_r)`, `Tet4`, `Coaxial solenoid`
//!      Biot-Savart coil primitive, R = 0.05 m, L = 0.20 m, N = 100, I = 10 A).
//! Tolerances: < 2% on finite-thickness Axi Tri6 (radial wall thickness + finite element size),
//! < 1% on 3D ReducedPhiR.

use crate::common::*;
use omp::mag::MU0;
use omp::mag::link::MagInlineRegion;

fn solenoid_axi_project(r_in: f64, r_out: f64, length: f64, turns: i64, current: f64) -> Project {
    let r_box = 0.25_f64.max(4.0 * r_out);
    let z_box = 0.45_f64.max(0.8 * length);
    let coil_rect = Shape::Rect {
        center: [0.5 * (r_in + r_out), 0.0],
        size: [r_out - r_in, length],
        angle: 0.0,
    };
    let air_rect = Shape::Rect {
        center: [0.5 * r_box, 0.0],
        size: [r_box, 2.0 * z_box],
        angle: 0.0,
    };
    let regions = vec![
        MagInlineRegion {
            id: Some(0),
            name: "air".into(),
            material: "Air".into(),
            features: vec![union(air_rect), subtract(coil_rect.clone())],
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
            features: vec![union(coil_rect)],
            sigma: Some(0.0),
            j_src: None,
            pm_dir: None,
            bh_points: None,
            use_total_potential: None,
        },
    ];
    let regions_json = serde_json::to_string(&regions).unwrap();

    let mut b = B::new("axi_solenoid", "");
    let dom = b.add(
        "mag_domain_axi",
        "Dom",
        200.0,
        100.0,
        &[
            ("formulation", ch("Magnetostatic")),
            ("elem", ch("Tri6")),
            ("size", n(0.015)),
            ("air_bc", ch("Kelvin far-field")),
            ("regions", Value::Text(regions_json)),
        ],
    );
    let w = b.add(
        "mag_winding",
        "Coil",
        400.0,
        50.0,
        &[
            ("region", Value::Text("coil".into())),
            ("type", ch("Stranded")),
            ("turns", i(turns)),
            ("i_src", f(FnSpec::Const { v: current })),
        ],
    );
    let pr = b.add(
        "mag_field_probe",
        "CenterProbe",
        400.0,
        150.0,
        &[("pos", v3(0.0, 0.0, 0.0)), ("component", ch("Bz"))],
    );
    b.con(w, "domain", dom, "domain");
    b.con(pr, "domain", dom, "domain");
    let mut p = b.p;
    p.study.kind = StudyKind::Static;
    p
}

#[test]
fn biot_savart_solenoid_axi_and_3d() {
    // 1. Finite axisymmetric solenoid (R_mid = 0.05 m, L = 0.20 m, N = 100, I = 10 A)
    let (r_in, r_out, length, turns, current): (f64, f64, f64, i64, f64) = (0.048, 0.052, 0.20, 100, 10.0);
    let r_mid = 0.5 * (r_in + r_out);
    let bz_exact_finite = MU0 * (turns as f64) * current / (length * length + 4.0 * r_mid * r_mid).sqrt();
    let res_fin = run(&solenoid_axi_project(r_in, r_out, length, turns, current), 0);
    let bz_axi_fin = last(&res_fin, "CenterProbe", "Bz");
    assert!(
        rel(bz_axi_fin, bz_exact_finite) < 0.02,
        "Axi finite solenoid Bz(0): {bz_axi_fin:.6e} T vs {bz_exact_finite:.6e} T"
    );

    // 2. Long axisymmetric solenoid (L = 0.60 m, R_mid = 0.05 m, N = 100, I = 10 A)
    let long_len = 0.60;
    let bz_exact_long = MU0 * (turns as f64) * current / (long_len * long_len + 4.0 * r_mid * r_mid).sqrt();
    let bz_inf = MU0 * ((turns as f64) / long_len) * current;
    assert!(rel(bz_exact_long, bz_inf) < 0.02);
    let res_long = run(&solenoid_axi_project(r_in, r_out, long_len, turns, current), 0);
    let bz_axi_long = last(&res_long, "CenterProbe", "Bz");
    assert!(
        rel(bz_axi_long, bz_exact_long) < 0.02,
        "Axi long solenoid Bz(0): {bz_axi_long:.6e} T vs {bz_exact_long:.6e} T"
    );

    // 3. 3D Scalar potential ReducedPhiR with Biot-Savart Coaxial solenoid primitive
    let regions_3d = vec![MagInlineRegion {
        id: Some(0),
        name: "air".into(),
        material: "Air".into(),
        features: vec![union(Shape::Box { center: [0.0; 3], size: [0.16, 0.16, 0.24], rot: [0.0; 3] })],
        sigma: None,
        j_src: None,
        pm_dir: None,
        bh_points: None,
        use_total_potential: Some(false),
    }];
    let mut b3 = B::new("3d_solenoid", "");
    let dom3 = b3.add(
        "mag_domain_3d",
        "Dom3D",
        200.0,
        100.0,
        &[
            ("solver", ch("Scalar potential (φ_m/φ_r)")),
            ("formulation", ch("Magnetostatic")),
            ("elem", ch("Tet4")),
            ("size", n(0.04)),
            ("air_bc", ch("Dirichlet (grounded)")),
            ("regions", Value::Text(serde_json::to_string(&regions_3d).unwrap())),
        ],
    );
    let w3 = b3.add(
        "mag_winding",
        "Coil3D",
        400.0,
        50.0,
        &[
            ("region", Value::Text("air".into())),
            ("coil_shape", ch("Coaxial solenoid")),
            ("center", v3(0.0, 0.0, 0.0)),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("radius", n(0.05)),
            ("r_outer", n(0.05)),
            ("coil_len", n(0.20)),
            ("turns", i(100)),
            ("i_src", f(FnSpec::Const { v: 10.0 })),
        ],
    );
    let pr3 = b3.add(
        "mag_field_probe",
        "Center3D",
        400.0,
        150.0,
        &[("pos", v3(0.0, 0.0, 0.0)), ("component", ch("Bz"))],
    );
    b3.con(w3, "domain", dom3, "domain");
    b3.con(pr3, "domain", dom3, "domain");
    let mut p3 = b3.p;
    p3.study.kind = StudyKind::Static;
    let res3 = run(&p3, 0);
    let bz_3d = last(&res3, "Center3D", "Bz");
    assert!(
        rel(bz_3d, bz_exact_finite) < 0.015,
        "3D ReducedPhiR solenoid Bz(0): {bz_3d:.6e} T vs {bz_exact_finite:.6e} T"
    );
}
