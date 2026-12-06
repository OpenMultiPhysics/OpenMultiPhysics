//! Ideal permanent-magnet Halbach dipole cylinder (2D) & uniformly magnetized sphere (3D):
//!   1. 2D ideal Halbach dipole cylinder (R_i = 0.02 m, R_o = 0.04 m, p = 1 pole pair so M(θ) = M_0 ∠ 2θ,
//!      B_r = 1.2 T, μ_rec = 1.0): uniform interior bore field
//!        B_in = B_r * ln(R_o / R_i) = 1.2 * ln(2) = 0.831777 T,
//!      and near-zero exterior field.
//!   2. 3D uniformly magnetized sphere (R = 0.04 m, B_r = 1.2 T, μ_rec = 1.0, M = M_0 z_hat,
//!      demagnetization factor N = 1/3): uniform interior field
//!        B_in = (2 / (2 + μ_rec)) * B_r = (2 / 3) * 1.2 = 0.8000 T.
//! Tolerances: < 2% on 2D Tri6 Halbach cylinder, < 3% on 3D Tet4 sphere.

use crate::common::*;
use omp::mag::link::MagInlineRegion;

#[test]
fn pm_halbach_cylinder_and_3d_sphere() {
    // 1. 2D Halbach dipole cylinder (R_i = 0.02 m, R_o = 0.04 m, p = 1)
    let (r_i, r_o, br, mu_rec) = (0.02, 0.04, 1.2, 1.0);
    let r_box = 0.12;
    let halbach_ring = vec![
        union(Shape::Circle { center: [0.0, 0.0], r: r_o }),
        subtract(Shape::Circle { center: [0.0, 0.0], r: r_i }),
    ];
    let air_2d = vec![
        union(Shape::Circle { center: [0.0, 0.0], r: r_box }),
        subtract(Shape::Circle { center: [0.0, 0.0], r: r_o }),
        union(Shape::Circle { center: [0.0, 0.0], r: r_i }),
    ];
    let regions_2d = vec![
        MagInlineRegion {
            id: Some(0),
            name: "air".into(),
            material: "Air".into(),
            features: air_2d,
            sigma: None,
            j_src: None,
            pm_dir: None,
            bh_points: None,
            use_total_potential: None,
        },
        MagInlineRegion {
            id: Some(1),
            name: "magnet".into(),
            material: "Custom".into(),
            features: halbach_ring,
            sigma: None,
            j_src: None,
            pm_dir: None,
            bh_points: None,
            use_total_potential: None,
        },
    ];
    let mut b2 = B::new("halbach_2d", "");
    let dom2 = b2.add(
        "mag_domain_2d",
        "Dom2D",
        200.0,
        100.0,
        &[
            ("formulation", ch("Magnetostatic")),
            ("depth", n(0.05)),
            ("elem", ch("Tri6")),
            ("size", n(0.003)),
            ("air_bc", ch("Kelvin far-field")),
            ("regions", Value::Text(serde_json::to_string(&regions_2d).unwrap())),
        ],
    );
    let pm2 = b2.add(
        "mag_magnet",
        "Halbach",
        400.0,
        50.0,
        &[
            ("region", Value::Text("magnet".into())),
            ("grade", ch("Custom")),
            ("Br", n(br)),
            ("mu_rec", n(mu_rec)),
            ("Hcj", n(1e6)),
            ("dir_mode", ch("Halbach")),
            ("pole_pairs", i(1)),
        ],
    );
    let pr_in = b2.add(
        "mag_field_probe",
        "BoreProbe",
        400.0,
        120.0,
        &[("pos", v3(0.0, 0.0, 0.0)), ("component", ch("|B|"))],
    );
    let pr_out = b2.add(
        "mag_field_probe",
        "ExtProbe",
        400.0,
        180.0,
        &[("pos", v3(0.06, 0.0, 0.0)), ("component", ch("|B|"))],
    );
    b2.con(pm2, "domain", dom2, "domain");
    b2.con(pr_in, "domain", dom2, "domain");
    b2.con(pr_out, "domain", dom2, "domain");
    let mut p2 = b2.p;
    p2.study.kind = StudyKind::Static;
    let res2 = run(&p2, 0);

    let b_bore = last(&res2, "BoreProbe", "|B|");
    let b_ext = last(&res2, "ExtProbe", "|B|");
    let b_halbach_exact = br * (r_o / r_i).ln();
    assert!(
        rel(b_bore, b_halbach_exact) < 0.02,
        "2D Halbach bore |B|={b_bore:.5} T vs exact {b_halbach_exact:.5} T"
    );
    assert!(b_ext < 0.05 * b_bore, "2D Halbach exterior field should cancel: |B_ext|={b_ext:.5} T");

    // 2. 3D Uniformly magnetized sphere (R = 0.04 m, Br = 1.2 T, mu_rec = 1.0 -> B_in = 2/3 Br = 0.8 T)
    let r_sph = 0.04;
    let sph = Shape::Sphere { center: [0.0; 3], r: r_sph };
    let air_3d_box = Shape::Box { center: [0.0; 3], size: [0.28, 0.28, 0.28], rot: [0.0; 3] };
    let regions_3d = vec![
        MagInlineRegion {
            id: Some(0),
            name: "air".into(),
            material: "Air".into(),
            features: vec![union(air_3d_box), subtract(sph.clone())],
            sigma: None,
            j_src: None,
            pm_dir: None,
            bh_points: None,
            use_total_potential: Some(true),
        },
        MagInlineRegion {
            id: Some(1),
            name: "sphere".into(),
            material: "Custom".into(),
            features: vec![union(sph)],
            sigma: None,
            j_src: None,
            pm_dir: Some([0.0, 0.0, 1.0]),
            bh_points: None,
            use_total_potential: Some(true),
        },
    ];
    let mut b3 = B::new("pm_sphere_3d", "");
    let dom3 = b3.add(
        "mag_domain_3d",
        "Dom3D",
        200.0,
        100.0,
        &[
            ("solver", ch("Scalar potential (φ_m/φ_r)")),
            ("formulation", ch("Magnetostatic")),
            ("elem", ch("Tet4")),
            ("size", n(0.015)),
            ("air_bc", ch("Dirichlet (grounded)")),
            ("regions", Value::Text(serde_json::to_string(&regions_3d).unwrap())),
        ],
    );
    let pm3 = b3.add(
        "mag_magnet",
        "SpherePM",
        400.0,
        50.0,
        &[
            ("region", Value::Text("sphere".into())),
            ("grade", ch("Custom")),
            ("Br", n(br)),
            ("mu_rec", n(mu_rec)),
            ("Hcj", n(1e6)),
            ("dir_mode", ch("Uniform")),
            ("dir", v3(0.0, 0.0, 1.0)),
        ],
    );
    let pr3 = b3.add(
        "mag_field_probe",
        "Center3D",
        400.0,
        130.0,
        &[("pos", v3(0.0, 0.0, 0.0)), ("component", ch("Bz"))],
    );
    b3.con(pm3, "domain", dom3, "domain");
    b3.con(pr3, "domain", dom3, "domain");
    let mut p3 = b3.p;
    p3.study.kind = StudyKind::Static;
    let res3 = run(&p3, 0);

    let bz_sphere = last(&res3, "Center3D", "Bz");
    let bz_sphere_exact = (2.0 / (2.0 + mu_rec)) * br;
    assert!(
        rel(bz_sphere, bz_sphere_exact) < 0.04,
        "3D PM sphere Bz(0)={bz_sphere:.5} T vs (2/(2+μ_rec))·Br = {bz_sphere_exact:.5} T"
    );
}
