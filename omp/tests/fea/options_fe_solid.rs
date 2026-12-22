//! `fe_solid` Drucker-Prager `dp_match` ("Meaning of the yield stress") in uniaxial tension, against the closed form of the
//! finite-strain Hencky brick (the formulation of the triaxial yield test in this module).
//!
//! Sample: a quarter of a 0.2 m soil cube (example `fe_drucker_prager_uniaxial_tension_cases`: E = 50 MPa, nu = 0.3,
//! yield stress c = 100 kPa, friction angle 30 deg, no dilatancy, hardening slope H = 10 MPa); a tensile pressure on the
//! top face ramps to P = 150 kPa in 1 s and is held to 2 s; the lateral faces are free.
//!
//! Reference (de Souza Neto, Peric and Owen, *Computational Methods for Plasticity*, 2008, ch. 6 and 8; Drucker and
//! Prager, Q. Appl. Math. 10, 1952): the cone `sqrt(J2) + eta p = xi c` with `eta = tan(phi) / sqrt(3)`, `p = tr(tau) / 3`
//! positive in tension, and `sqrt(3) xi = 1 + t/3` (Tension), `1` (Shear), `1 - t/3` (Compression), `t = tan(phi)`.
//! Uniaxial tension (`sqrt(J2) = tau / sqrt(3)`, `p = tau / 3`) yields at `sqrt(3) xi c / (1 + t/3)` = 100.0, 83.9 and
//! 67.7 kPa; J2 yields at 100 kPa. With constant nominal pressure P on the top face the Kirchhoff stress is
//! `tau_a = lambda_a P`, the lateral Kirchhoff stress is zero, and the plastic flow is isochoric and non-dilatant:
//! `ln lambda_a = tau_a / E + eps_p`, `ln lambda_l = -nu tau_a / E - eps_p / 2`,
//! `eps_p = max(f, 0) / (sqrt(3) xi^2 H)` with `f = tau_a / sqrt(3) + eta tau_a / 3 - xi c` (fixed point in `lambda_a`).
//! The top displacement after the hold is `(lambda_a - 1) L`, L = 0.2 m. The J2 sample uses `eta = 0`, `xi = 1/sqrt(3)`.
//!
//! Tolerance 0.45 %: the samples read -0.21 % to -0.28 % from the closed form (the brick solves the finite-strain return
//! mapping; the 150 kPa hold is long enough for the Kelvin damping `beta = 0.005 s` to decay).
//! The Tension match must not be mistaken for the Shear match: its sample is stiffer after yield than J2 (slope
//! `(1 + t/3) H` against `H`), the Shear and Compression samples yield earlier and end up softer.

use crate::common::*;

const E: f64 = 5e7;
const NU: f64 = 0.3;
const C_COH: f64 = 1e5;
const H_SLOPE: f64 = 1e7;
const PRESSURE: f64 = 1.5e5;
const HEIGHT: f64 = 0.2;

fn kirchhoff_top_displacement(eta: f64, xi: f64) -> f64 {
    let s3 = 3.0_f64.sqrt();
    let (mut lam_a, mut lam_l) = (1.0_f64, 1.0_f64);
    for _ in 0..200 {
        let tau_a = lam_a * PRESSURE;
        let f = tau_a / s3 + eta * tau_a / 3.0 - xi * C_COH;
        let ep = f.max(0.0) / (s3 * xi * xi * H_SLOPE);
        lam_a = (tau_a / E + ep).exp();
        lam_l = (-NU * tau_a / E - 0.5 * ep).exp();
    }
    let _ = lam_l;
    (lam_a - 1.0) * HEIGHT
}

#[test]
fn drucker_prager_match_choice_sets_the_uniaxial_tensile_yield_and_the_final_stretch() {
    let s3 = 3.0_f64.sqrt();
    let t = 30.0_f64.to_radians().tan();
    let eta = t / s3;
    // the J2 sample of the demo (case 0) is the reference; case 1..3 are Drucker-Prager samples whose match is set below
    let u_j2 = {
        let r = run(&demo_id("fe_drucker_prager_uniaxial_tension_cases"), 0);
        last(&r, "Soil", "z1 mean displacement z")
    };
    let e_j2 = kirchhoff_top_displacement(0.0, 1.0 / s3);
    measure("dp_match_j2_uz", u_j2, e_j2);
    assert_rel_close(u_j2, e_j2, 4.5e-3, "J2 top displacement of the tension sample");

    // (kind, key, option, case index, sqrt(3) xi)
    let rows: [(&str, &str, &str, usize, f64); 3] = [
        ("fe_solid", "dp_match", "Tension", 1, 1.0 + t / 3.0),
        ("fe_solid", "dp_match", "Shear", 2, 1.0),
        ("fe_solid", "dp_match", "Compression", 3, 1.0 - t / 3.0),
    ];
    let mut got = Vec::new();
    for (kind, key, option, case, s3xi) in rows {
        let mut p = demo_id("fe_drucker_prager_uniaxial_tension_cases");
        set_attr(&mut p, kind, key, ch(option));
        let r = run(&p, case);
        let uz = last(&r, "Soil", "z1 mean displacement z");
        let exact = kirchhoff_top_displacement(eta, s3xi / s3);
        measure(&format!("dp_match_{option}_uz"), uz, exact);
        assert_rel_close(uz, exact, 4.5e-3, &format!("{key} = {option}: top displacement at 150 kPa"));
        // the elastic line alone would give P L / E = 0.60 mm; every sample has yielded at 150 kPa
        assert!(uz > 1.2 * PRESSURE * HEIGHT / E, "{key} = {option}: no plastic strain ({uz} m)");
        got.push(uz);
    }
    // Tension match: same strength as J2 but a stiffer hardening branch, so less displacement than J2;
    // Shear and Compression yield earlier (83.9 and 67.7 kPa), more displacement
    assert!(got[0] < u_j2, "Tension match {} m must be below J2 {u_j2} m", got[0]);
    assert!(u_j2 < got[1] && got[1] < got[2], "ordering J2 < Shear < Compression: {u_j2} {} {}", got[1], got[2]);
}

#[test]
fn drucker_prager_cap_compacts_plastically_under_hydrostatic_compression() {
    // Hydrostatic compression of the triaxial soil cube (E = 50 MPa, nu = 0.3, L = 0.2 m) with an elliptic cap
    // hardening table p_b(alpha) = 200 kPa + 10 MPa * alpha.
    // Below cap (p = 150 kPa): elastic lambda = exp(-(1 - 2 nu) * tau / E).
    // Above cap (p = 300 kPa): alpha = (p_b - 200 kPa) / 10 MPa > 0 adds isotropic plastic compaction alpha / 3 per axis.
    let (kind, key, option) = ("fe_solid", "plasticity", "Drucker-Prager cap");
    let run_hydro = |p_hydro: f64| -> f64 {
        let mut p = demo_id("fe_drucker_prager_triaxial");
        set_attr(&mut p, kind, key, ch(option));
        set_attr(&mut p, "fe_solid", "cap_beta", n(0.0));
        set_attr(&mut p, "fe_solid", "cap_hardening", Value::Text("0:2e5, 0.05:7e5".into()));
        set_attr(&mut p, "fe_solid", "beta", n(0.002));
        for c in &mut p.components {
            if matches!(c.name.as_str(), "Confinement X" | "Confinement Y" | "Axial pressure") {
                c.params.insert("p".into(), n(p_hydro));
                c.params.insert(
                    "fn".into(),
                    f(FnSpec::Table { pts: vec![[0.0, 0.0], [0.8, 1.0], [2.0, 1.0]] }),
                );
            }
        }
        p.study.t_end = 2.0;
        let r = run(&p, 1);
        last(&r, "Soil", "z1 mean displacement z")
    };

    let exact_hydro = |p_hydro: f64, pb0: f64, h_cap: f64| -> f64 {
        let mut lam = 1.0_f64;
        for _ in 0..200 {
            let p_eff = lam * p_hydro;
            let eps_e = (1.0 - 2.0 * NU) * p_eff / E;
            let alpha = ((p_eff - pb0) / h_cap).max(0.0);
            lam = (-(eps_e + alpha / 3.0)).exp();
        }
        (lam - 1.0) * HEIGHT
    };

    let uz_el = run_hydro(150e3);
    let exact_el = exact_hydro(150e3, 200e3, 10e6);
    measure("dp_cap_hydro_150kpa_uz", uz_el, exact_el);
    assert_rel_close(uz_el, exact_el, 0.02, "below-cap hydrostatic elastic displacement");

    let uz_cap = run_hydro(300e3);
    let exact_cap = exact_hydro(300e3, 200e3, 10e6);
    let elastic_300 = exact_hydro(300e3, 1e9, 10e6);
    measure("dp_cap_hydro_300kpa_uz", uz_cap, exact_cap);
    assert!(uz_cap < elastic_300 * 1.5, "cap must compact strictly beyond elastic line: {uz_cap} vs {elastic_300}");
    assert_rel_close(uz_cap, exact_cap, 0.05, "above-cap hydrostatic compaction displacement");
}
