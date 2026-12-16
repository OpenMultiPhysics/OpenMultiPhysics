//! Yield point of the Drucker-Prager cone (and of J2) in a confined axial compression test, against the closed form.
//!
//! For an axisymmetric stress state with confinement s and axial stress σa (compression positive), q = σa − s and the mean
//! stress p = (σa + 2 s) / 3. The linear cone √J2 + η p_t = ξ c (η = tan φ / √3, p_t = tr σ / 3 tension positive) reads
//! q + tan φ · p_t = √3 ξ c, and yields at
//!   σy = (√3 ξ c + s (1 + 2 tan φ / 3)) / (1 − tan φ / 3)
//! with √3 ξ = 1 − tan φ / 3 (cone matched at uniaxial compression) or 1 (matched at pure shear), and at σy = c + s for J2
//! (von Mises). With c = 100 kPa, s = 100 kPa and φ = 30 deg: 200 kPa (J2), 271.49 kPa (compression match) and 295.33 kPa
//! (shear match). de Souza Neto, Peric and Owen, Computational Methods for Plasticity (2008), chapters 6 and 8; Drucker and
//! Prager, Q. Appl. Math. 10 (1952).
//!
//! Above yield, with non-associated flow without dilatancy (`d alpha = sqrt(3) xi d eps_p`), the small-strain plastic
//! axial strain slope is
//!   d eps_p / d sigma_a = (1 - tan phi / 3) / (3 xi^2 H)
//!                       = [1 / (H sqrt(3) xi)] * (1 - tan phi / 3) / (sqrt(3) xi)
//! (J2: phi = 0, sqrt(3) xi = 1 -> 1 / H; compression match: 1 / ((1 - tan phi / 3) H); shear match: (1 - tan phi / 3) / H).
//! In the finite-strain Hencky brick (`ChElementHexaANCF_3813_9`), the return mapping acts on Kirchhoff stress
//! tau = J sigma, and constant nodal forces impose nominal pressures p_a, s so tau_a = lambda_a p_a and
//! tau_l = lambda_l s (with isochoric plastic flow -ln lambda_a = eps_e_a + eps_p, -ln lambda_l = eps_e_l - 0.5 eps_p).
//!
//! The model is the soil sample of the triaxial example (quarter of a 0.2 m cube, ANCF 3813_9 bricks of 0.05 m, E = 50 MPa,
//! nu = 0.3, confinement ramped to s first, then the axial pressure):
//! 1. Yield point and post-yield slope test (hardening slope H = 1 MPa, reduced Kelvin damping beta = 0.002 and settled
//!    hold to t = 2.4 s so viscous stress decays below 0.1 %): runs at 0.99, 1.01 and 1.03 sigma_y verify:
//!    - 0.99 sigma_y is elastic within 1 %;
//!    - extrapolated yield stress matches closed-form sigma_y within 1 % and ranks J2 < compression < shear;
//!    - post-yield slope (p2 - p1) / (0.02 sigma_y) matches the exact analytical finite-strain Kirchhoff + constant-force
//!      slope within 2 %.
//! 2. Full `fe_drucker_prager_triaxial` demo (H = 10 MPa, p_a = 340 kPa): final top displacements match the exact
//!    Kirchhoff + constant-force closed form (-3.717 / -2.649 / -1.766 mm) within 2 %.

use crate::common::*;

const E: f64 = 5e7;
const NU: f64 = 0.3;
const C_COH: f64 = 1e5;
const CONFINE: f64 = 1e5;
const SY: [f64; 3] = [200e3, 271.494066e3, 295.325422e3];
const HEIGHT: f64 = 0.2;

/// Exact finite-strain Kirchhoff + constant-force axisymmetric equilibrium for J2 (case 0),
/// Drucker-Prager compression match (case 1), and Drucker-Prager shear match (case 2).
/// Returns `(uz_top [m], eps_axial_engineering [>0 in compression])`.
fn kirchhoff_exact(case: usize, pa: f64, h_slope: f64) -> (f64, f64) {
    let t = 30.0_f64.to_radians().tan();
    let s3 = 3.0_f64.sqrt();
    let (eta, xi) = match case {
        0 => (0.0, 1.0 / s3),
        1 => (t / s3, (1.0 - t / 3.0) / s3),
        2 => (t / s3, 1.0 / s3),
        _ => unreachable!(),
    };
    let (mut lam_a, mut lam_l) = (1.0_f64, 1.0_f64);
    for _ in 0..200 {
        let tau_a = lam_a * pa;
        let tau_l = lam_l * CONFINE;
        let ee_a = (tau_a - 2.0 * NU * tau_l) / E;
        let ee_l = ((1.0 - NU) * tau_l - NU * tau_a) / E;
        let f = (tau_a - tau_l) / s3 - eta * (tau_a + 2.0 * tau_l) / 3.0 - xi * C_COH;
        let ep_a = (f / (s3 * xi * xi * h_slope)).max(0.0);
        lam_a = (-(ee_a + ep_a)).exp();
        lam_l = (-(ee_l - 0.5 * ep_a)).exp();
    }
    ((lam_a - 1.0) * HEIGHT, -(lam_a - 1.0))
}

/// Axial strain (compression positive) gained between the end of the confinement ramp (t = 0.4 s) and the end of the settled hold.
fn axial_strain(case: usize, pa: f64) -> f64 {
    let mut p = demo_id("fe_drucker_prager_triaxial");
    set_attr(&mut p, "fe_solid", "hardening_slope", n(1e6));
    set_attr(&mut p, "fe_solid", "beta", n(0.002));
    for c in &mut p.components {
        match c.name.as_str() {
            "Confinement X" | "Confinement Y" => {
                c.params.insert("fn".into(), f(FnSpec::Table { pts: vec![[0.0, 0.0], [0.4, 1.0], [2.4, 1.0]] }));
            }
            "Axial pressure" => {
                c.params.insert("p".into(), n(pa));
                c.params.insert(
                    "fn".into(),
                    f(FnSpec::Table { pts: vec![[0.0, 0.0], [0.4, 0.0], [1.4, 1.0], [2.4, 1.0]] }),
                );
            }
            _ => {}
        }
    }
    p.study.t_end = 2.4;
    let r = run(&p, case);
    let u = channel(&r, "Soil", "z1 mean displacement z");
    let k0 = r.time.iter().position(|&t| t >= 0.4 - 1e-9).expect("t = 0.4 s sample");
    -(u[u.len() - 1] - u[k0]) / HEIGHT
}

#[test]
fn drucker_prager_triaxial_yield_matches_cone() {
    let mut yields = [0.0; 3];
    for case in 0..3 {
        let sy = SY[case];
        let e_el = axial_strain(case, 0.99 * sy);
        let pred = 0.99 * sy / E;
        assert!(
            rel(e_el, pred) < 0.01,
            "case {case}: below yield strain {e_el:.6e} should be sigma/E = {pred:.6e} (err {:.3} %)",
            100.0 * rel(e_el, pred)
        );
        let e_eff = 0.99 * sy / e_el;
        let (f1, f2) = (1.01, 1.03);
        let e1 = axial_strain(case, f1 * sy);
        let e2 = axial_strain(case, f2 * sy);
        let (p1, p2) = (e1 - f1 * sy / e_eff, e2 - f2 * sy / e_eff);
        // plastic flow is clearly under way just above yield and keeps growing
        assert!(p1 > 5e-4 && p2 > 2.5 * p1, "case {case}: plastic strain {p1:.3e} at 1.01 sy, {p2:.3e} at 1.03 sy");
        let est = (f1 - p1 / (p2 - p1) * (f2 - f1)) * sy;
        yields[case] = est;
        assert!(
            rel(est, sy) < 0.01,
            "case {case}: extrapolated yield {est:.1} Pa, closed form {sy:.1} Pa (err {:.3} %)",
            100.0 * rel(est, sy)
        );
        // Exact analytical Kirchhoff + constant-force post-yield slope check
        let (_, k0) = kirchhoff_exact(case, 0.0, 1e6);
        let (_, k_el) = kirchhoff_exact(case, 0.99 * sy, 1e6);
        let e_eff_ref = 0.99 * sy / (k_el - k0);
        let (_, k1) = kirchhoff_exact(case, f1 * sy, 1e6);
        let (_, k2) = kirchhoff_exact(case, f2 * sy, 1e6);
        let slope_ref = ((k2 - k0 - f2 * sy / e_eff_ref) - (k1 - k0 - f1 * sy / e_eff_ref)) / ((f2 - f1) * sy);
        let slope_sim = (p2 - p1) / ((f2 - f1) * sy);
        assert!(
            rel(slope_sim, slope_ref) < 0.02,
            "case {case}: post-yield slope {slope_sim:.5e} Pa^-1 vs exact Kirchhoff {slope_ref:.5e} Pa^-1 (err {:.2} %)",
            100.0 * rel(slope_sim, slope_ref)
        );
    }
    assert!(yields[0] < yields[1] && yields[1] < yields[2], "yield ranking J2 < compression < shear: {yields:?}");
}

#[test]
fn drucker_prager_triaxial_demo_displacements() {
    let p = demo_id("fe_drucker_prager_triaxial");
    for case in 0..3 {
        let r = run(&p, case);
        let uz = last(&r, "Soil", "z1 mean displacement z");
        let (uz_ref, _) = kirchhoff_exact(case, 3.4e5, 1e7);
        assert!(
            rel(uz, uz_ref) < 0.02,
            "case {case}: demo top displacement {:.4} mm vs exact Kirchhoff {:.4} mm (err {:.2} %)",
            uz * 1e3,
            uz_ref * 1e3,
            100.0 * rel(uz, uz_ref)
        );
    }
}
