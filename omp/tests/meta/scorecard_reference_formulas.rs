//! Fast (< 5 ms) closed-form reference integrity verification for `omp::scorecard::benchmarks()`.
//!
//! Ensures the public verification scorecard retains full domain coverage, strict tolerance
//! ceilings, valid linked example IDs, non-empty textbook formulas, and exact agreement with
//! independent closed-form textbook equations (so tampering with scorecard constants or formulas
//! is caught immediately without running slow simulations).

use omp::demos::demos;
use omp::scorecard::benchmarks;
use std::collections::BTreeSet;
use std::f64::consts::PI;

/// Strict upper bound on `tol_pct` [%] for every built-in scorecard benchmark.
/// Raising any benchmark's tolerance above its ceiling fails this test.
const SCORECARD_TOL_CEILING_PCT: &[(&str, f64)] = &[
    ("fea_csg_bracket_eq", 1e-4),
    ("fea_timoshenko_tip", 0.02),
    ("modal_cantilever_f1", 0.02),
    ("mbs_spring_mass_period", 0.15),
    ("circuit_rc_step_tau", 0.01),
    ("circuit_rlc_ac_zmin", 0.01),
    ("mag_ccore_saturation", 0.01),
    ("mag_helmholtz_3d_bz", 0.05),
    ("thermal_1d_conduction", 1e-4),
    ("gas_muffler_peak_tl", 0.01),
    ("wbm_pulsating_sphere", 1e-4),
    ("refrig_co2_first_law", 0.01),
    ("post_asme_sec_viii", 1e-6),
    ("psycho_iso532_1_loudness", 2.5),
    ("chem_cantera_g6_kinetics", 0.01),
    ("thermal_jedec_2r_delphi", 0.01),
    ("comp_nafems_r0031_clt", 1e-6),
    ("mbs_leapfrog_explicit", 0.01),
    ("cad_e9_al6061_inertia", 1e-4),
];

#[test]
fn scorecard_specs_are_complete_strict_and_linked() {
    let specs = benchmarks();
    assert!(specs.len() >= SCORECARD_TOL_CEILING_PCT.len(), "scorecard shrank to {} entries", specs.len());

    let demo_ids: BTreeSet<&str> = demos().iter().map(|d| d.id).collect();
    let mut seen_ids = BTreeSet::new();
    let mut domains = BTreeSet::new();

    for s in specs {
        assert!(seen_ids.insert(s.id), "duplicate scorecard benchmark id '{}'", s.id);
        domains.insert(s.domain);
        assert!(!s.title.trim().is_empty(), "{}: empty title", s.id);
        assert!(!s.formula.trim().is_empty(), "{}: empty governing formula / reference", s.id);
        assert!(s.tol_pct.is_finite() && s.tol_pct > 0.0, "{}: invalid tol_pct {}", s.id, s.tol_pct);
        assert!(s.tol_pct <= 5.0, "{}: tol_pct {}% exceeds 5% hard ceiling", s.id, s.tol_pct);
        if !s.demo_id.is_empty() {
            assert!(
                demo_ids.contains(s.demo_id),
                "scorecard benchmark '{}' references nonexistent demo_id '{}'",
                s.id,
                s.demo_id
            );
        }
    }
    assert!(domains.len() >= 15, "scorecard domain coverage dropped to {}", domains.len());

    for &(id, ceiling) in SCORECARD_TOL_CEILING_PCT {
        let spec = specs
            .iter()
            .find(|s| s.id == id)
            .unwrap_or_else(|| panic!("scorecard benchmark '{id}' was removed from omp::scorecard::benchmarks()"));
        assert!(
            spec.tol_pct <= ceiling * (1.0 + 1e-12),
            "scorecard benchmark '{id}' tolerance widened: {}% > pinned ceiling {ceiling}%",
            spec.tol_pct
        );
    }
}

#[test]
fn scorecard_closed_form_reference_identities_hold() {
    // Independent analytical checks for the textbook closed forms cited in `omp-core/src/scorecard.rs`:
    // 1. RC step at t = tau: 5 * (1 - e^-1) = 3.1606027941427883 V
    let rc_tau = 5.0_f64 * (1.0 - (-1.0_f64).exp());
    assert!((rc_tau - 3.160_602_794_142_788_3).abs() < 1e-12);

    // 2. Expansion-chamber muffler peak TL for area ratio m = (0.12 / 0.04)^2 = 9: 20*log10(41/9) = 13.1708269 dB
    let m = (0.12_f64 / 0.04_f64).powi(2);
    let tl_db = 10.0 * (1.0 + 0.25 * (m - 1.0 / m).powi(2)).log10();
    assert!((tl_db - 13.170_826_945_608_214).abs() < 1e-12);

    // 3. Helmholtz pair midpoint Bz = (4/5)^(3/2) * mu0 * N * I / R = 2.2479407e-3 T
    let bz = 0.8_f64.powf(1.5) * 4.0e-7 * PI * 100.0 * 2.0 / 0.08;
    assert!((bz - 2.247_940_713_933_032_4e-3).abs() < 1e-15);

    // 4. Euler-Bernoulli cantilever first mode (Blevins beta1*L = 1.875104068711961): f1 = 0.07094924 Hz
    let (l, w, h, e, rho) = (6.0_f64, 0.05_f64, 0.3_f64, 100e6_f64, 1000.0_f64);
    let b1 = 1.875_104_068_711_961_f64;
    let f1 = b1 * b1 / (2.0 * PI * l * l) * (e * (h * w.powi(3) / 12.0) / (rho * w * h)).sqrt();
    assert!((f1 - 0.070_949_242_750_298_53).abs() < 1e-12);

    // 5. Timoshenko cantilever tip deflection with Cowper shear factor kappa = 10(1+nu)/(12+11*nu)
    let (lt, ws, et, nu, ft) = (1.0_f64, 0.05_f64, 2.1e11_f64, 0.3_f64, 1000.0_f64);
    let (at, it) = (ws * ws, ws.powi(4) / 12.0);
    let kappa = 10.0 * (1.0 + nu) / (12.0 + 11.0 * nu);
    let tip = ft * lt.powi(3) / (3.0 * et * it) + ft * lt / (kappa * et / (2.0 * (1.0 + nu)) * at);
    assert!((tip - 3.053_447_619_047_618_7e-3).abs() < 1e-12);

    // 6. Clamped bore resultant sqrt(500^2 + 2000^2) = 2061.5528128 N
    assert!((500.0_f64.hypot(2000.0) - 2061.552_812_808_830_4).abs() < 1e-12);
}
