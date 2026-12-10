//! Vector-potential probe (`mag_field_probe`, component 'Az') in 2D planar and axisymmetric domains.
//!   1. Long straight wire (radius a = 10 mm, I = 100 A, depth 1 m) in a disc of radius R = 0.2 m with A_z = 0 on its rim.
//!      Outside the wire (Ampere + B = curl A): A_z(r) = (mu_0 I / 2 pi) ln(R / r), so
//!        A_z(r1) - A_z(r2) = (mu_0 I / 2 pi) ln(r2 / r1) = 2e-5 * ln(r2 / r1) Wb/m,
//!      with 1.3863e-5 Wb/m for the radii (0.03, 0.06) and (0.06, 0.12) m, and A_z(0.03) = 3.794e-5 Wb/m.
//!      The same probes read B_y = -dA_z/dx = mu_0 I / (2 pi r) on the +x axis (sign of the probe agrees with it).
//!   2. Finite thin solenoid (R = 0.03 m, h = 0.6 m, N = 200, I = 5 A) in an axisymmetric domain: the 'Az' channel is the flux
//!      function r*A_phi, which satisfies r*A_phi(r) = integral_0^r r' B_z dr'. Near the mid-plane B_z is uniform to a few
//!      percent over r <= 0.02 m, so r*A_phi(0.02) - r*A_phi(0.01) = B_z (0.02^2 - 0.01^2) / 2 and, for the sheet-current
//!      solenoid, B_z = mu_0 N I / sqrt(h^2 + 4 R^2) = 2.084 mT on the axis at the mid-plane.
//!   3. An 'Az' probe in a 3D domain is a model-check error (no unique A_z in the 3D formulations).
//! Tolerances: 2 % on the potential differences of the wire (Tri6, 6 mm elements), 1.5 % between r*A_phi and the integral of the
//! probed B_z, 4 % on the finite-solenoid field estimate.

use crate::common::*;
use omp::mag::MU0;
use omp::mag::link::MagInlineRegion;
use std::f64::consts::PI;

fn region(id: u32, name: &str, features: Vec<Feature>) -> MagInlineRegion {
    MagInlineRegion {
        id: Some(id),
        name: name.into(),
        material: if id == 0 { "Air".into() } else { "Copper".into() },
        features,
        sigma: if id == 0 { None } else { Some(0.0) },
        j_src: None,
        pm_dir: None,
        bh_points: None,
        use_total_potential: None,
    }
}

#[test]
fn az_probe_wire_and_solenoid() {
    // 1. Straight wire.
    let (a, r_box, current) = (0.01, 0.2, 100.0);
    let wire = Shape::Circle { center: [0.0, 0.0], r: a };
    let regions = vec![
        region(0, "air", vec![union(Shape::Circle { center: [0.0, 0.0], r: r_box }), subtract(wire.clone())]),
        region(1, "wire", vec![union(wire)]),
    ];
    let mut b = B::new("az_wire", "");
    let dom = b.add(
        "mag_domain_2d",
        "Dom",
        200.0,
        100.0,
        &[
            ("formulation", ch("Magnetostatic")),
            ("depth", n(1.0)),
            ("elem", ch("Tri6")),
            ("size", n(0.006)),
            ("air_bc", ch("Dirichlet A=0")),
            ("regions", Value::Text(serde_json::to_string(&regions).unwrap())),
        ],
    );
    let w = b.add(
        "mag_winding",
        "Wire",
        400.0,
        100.0,
        &[
            ("region", Value::Text("wire".into())),
            ("type", ch("Stranded")),
            ("turns", i(1)),
            ("i_src", f(FnSpec::Const { v: current })),
        ],
    );
    b.con(w, "domain", dom, "domain");
    let radii = [0.03, 0.06, 0.12];
    for (k, r) in radii.iter().enumerate() {
        let pr = b.add(
            "mag_field_probe",
            &format!("P{k}"),
            400.0,
            200.0 + 100.0 * k as f32,
            &[("pos", v3(*r, 0.0, 0.0)), ("component", ch("Az"))],
        );
        b.con(pr, "domain", dom, "domain");
    }
    let mut p = b.p;
    p.study.kind = StudyKind::Static;
    let res = run(&p, 0);

    let az: Vec<f64> = (0..3).map(|k| last(&res, &format!("P{k}"), "Az")).collect();
    let by0 = last(&res, "P0", "By");
    let k0 = MU0 * current / (2.0 * PI);
    assert!(by0 > 0.0, "wire By at +x must be positive by right-hand rule, got {by0:.6e} T");
    assert!(
        rel(by0, k0 / radii[0]) < 0.02,
        "wire By at r = 0.03 m: {by0:.6e} T vs {:.6e} T",
        k0 / radii[0]
    );
    for (k, r) in radii.iter().enumerate() {
        // The signal channel of an 'Az' probe carries the same value.
        assert_eq!(last(&res, &format!("P{k}"), "signal"), az[k], "signal of an Az probe is Az");
        let exp = k0 * (r_box / r).ln();
        assert!(az[k] > 0.0, "wire Az({r}) must be positive, got {:.6e} Wb/m", az[k]);
        assert!(rel(az[k], exp) < 0.03, "wire Az({r}) = {:.6e} Wb/m vs {exp:.6e} Wb/m", az[k]);
    }
    for (k, pair) in [(0usize, 1usize), (1, 2)] {
        let d = az[k] - az[pair];
        let exp = k0 * (radii[pair] / radii[k]).ln();
        assert!(rel(d, exp) < 0.02, "wire Az({}) - Az({}) = {d:.6e} Wb/m vs {exp:.6e} Wb/m", radii[k], radii[pair]);
    }

    // 2. Axisymmetric solenoid: r*A_phi against the integral of B_z.
    let (r_a, r_b, h, turns, cur) = (0.029, 0.031, 0.60, 200, 5.0);
    let coil = Shape::Rect { center: [0.5 * (r_a + r_b), 0.0], size: [r_b - r_a, h], angle: 0.0 };
    let air = Shape::Rect { center: [0.15, 0.0], size: [0.30, 1.00], angle: 0.0 };
    let regions_axi = vec![region(0, "air", vec![union(air), subtract(coil.clone())]), region(1, "coil", vec![union(coil)])];
    let mut bx = B::new("az_axi", "");
    let dom = bx.add(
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
    let w = bx.add(
        "mag_winding",
        "Sol",
        400.0,
        100.0,
        &[
            ("region", Value::Text("coil".into())),
            ("type", ch("Stranded")),
            ("turns", i(turns)),
            ("i_src", f(FnSpec::Const { v: cur })),
        ],
    );
    bx.con(w, "domain", dom, "domain");
    for (name, r) in [("Q1", 0.01), ("Q2", 0.02)] {
        let pr = bx.add(
            "mag_field_probe",
            name,
            400.0,
            if r < 0.015 { 200.0 } else { 300.0 },
            &[("pos", v3(r, 0.0, 0.0)), ("component", ch("Az"))],
        );
        bx.con(pr, "domain", dom, "domain");
    }
    let mut pax = bx.p;
    pax.study.kind = StudyKind::Static;
    let rax = run(&pax, 0);
    let (u1, u2) = (last(&rax, "Q1", "Az"), last(&rax, "Q2", "Az"));
    let (bz1, bz2) = (last(&rax, "Q1", "Bz"), last(&rax, "Q2", "Bz"));
    let bz_mean = 0.5 * (bz1 + bz2);
    let du = u2 - u1;
    let du_from_b = bz_mean * (0.02f64.powi(2) - 0.01f64.powi(2)) / 2.0;
    assert!(
        rel(du, du_from_b) < 0.015,
        "r*A_phi(0.02) - r*A_phi(0.01) = {du:.6e} Wb vs B_z integral {du_from_b:.6e} Wb"
    );
    let bz_sheet = MU0 * turns as f64 * cur / (h * h + 4.0 * 0.03f64.powi(2)).sqrt();
    assert!(bz1 > 0.0 && bz2 > 0.0, "solenoid B_z must be positive (+phi current), got ({bz1:.6e}, {bz2:.6e}) T");
    assert!(u1 > 0.0 && u2 > 0.0, "solenoid r*A_phi must be positive, got ({u1:.6e}, {u2:.6e}) Wb");
    assert!(rel(bz_mean, bz_sheet) < 0.04, "solenoid B_z {bz_mean:.6e} T vs sheet estimate {bz_sheet:.6e} T");

    // 3. 'Az' in a 3D domain is rejected by the model check.
    let mut b3 = B::new("az_3d", "");
    let dom3 = b3.add("mag_domain_3d", "Dom3", 200.0, 100.0, &[]);
    let pr3 = b3.add("mag_field_probe", "P3", 400.0, 100.0, &[("pos", v3(0.0, 0.0, 0.0)), ("component", ch("Az"))]);
    b3.con(pr3, "domain", dom3, "domain");
    let errs = validation_errors(&b3.p);
    assert!(errs.iter().any(|e| e.contains("'Az'")), "3D Az probe must be a model-check error: {errs:?}");
}
