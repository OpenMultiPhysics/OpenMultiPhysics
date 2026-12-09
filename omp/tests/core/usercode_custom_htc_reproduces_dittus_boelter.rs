//! Custom 1D correlations, material law, source term and KPI as user-code modules (`builtin:physics`, WAT text with its
//! own exp / ln / pow) against the built-in formulas of the program:
//! - `omp_htc` = Dittus-Boelter h = 0.023 Re^0.8 Pr^n k / D (n = 0.4 heating, 0.3 cooling) against
//!   `hyd::friction::dittus_boelter`;
//! - `omp_friction` = 64/Re (laminar) and Blasius 0.3164 Re^-1/4;
//! - `omp_property` = Arrhenius law against `PropLaw::Arrhenius`;
//! - `omp_source` = Gaussian, `omp_kpi` = RMS of a sine (1/sqrt 2).

use omp::hyd::friction::dittus_boelter;
use omp::materials::{MaterialState, PropLaw};
use omp::usercode::{FrictionHook, HtcHook, KpiHook, PropertyHook, SourceHook};

const MODULE: &str = "builtin:physics";

fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(1e-300)
}

#[test]
fn custom_h_correlation_reproduces_dittus_boelter() {
    let heating = HtcHook::new(MODULE, &[]).unwrap();
    let cooling = HtcHook::new(MODULE, &[1.0, 0.0, 0.3]).unwrap();
    let (k, d) = (0.6, 0.02);
    let mut worst: f64 = 0.0;
    for &re in &[1.0e4, 2.5e4, 5.0e4, 1.2e5, 1.0e6] {
        for &pr in &[0.7, 3.3, 7.0, 25.0] {
            let h = heating.h(re, pr, k, d, 50.0, 1.0).unwrap();
            let reference = dittus_boelter(re, pr, true) * k / d;
            worst = worst.max(rel(h, reference));
            let hc = cooling.h(re, pr, k, d, 50.0, 1.0).unwrap();
            worst = worst.max(rel(hc, dittus_boelter(re, pr, false) * k / d));
        }
    }
    assert!(worst < 1e-12, "largest relative deviation from Dittus-Boelter {worst}");
    // water at Re = 5e4, Pr = 7: Nu = 0.023 * 5e4^0.8 * 7^0.4 = 0.023 * 5745 * 2.178 ≈ 287.7 -> h = Nu k / D ≈ 8.63 kW/m2K
    let h = heating.h(5.0e4, 7.0, k, d, 50.0, 1.0).unwrap();
    assert!((h - 8631.06).abs() < 0.5, "h = {h}");
}

#[test]
fn custom_friction_factor_is_laminar_then_blasius() {
    let f = FrictionHook::new(MODULE, &[]).unwrap();
    assert!(rel(f.f(1000.0, 0.0).unwrap(), 0.064) < 1e-14);
    for &re in &[1e4, 3e4, 1e5] {
        assert!(rel(f.f(re, 0.0).unwrap(), 0.3164 * re.powf(-0.25)) < 1e-12, "Re = {re}");
    }
    // a non-physical Reynolds number is reported through the module's status, not as a value
    let e = f.f(-5.0, 0.0).unwrap_err();
    assert!(e.to_string().contains("status 3"), "{e}");
}

#[test]
fn custom_property_law_matches_the_arrhenius_law() {
    let (pre, ea_r) = (2.5e3, 8000.0);
    let hook = PropertyHook::new(MODULE, &[pre, ea_r]).unwrap();
    let law = PropLaw::Arrhenius { pre, ea_over_r: ea_r };
    for &t in &[250.0, 293.15, 500.0, 800.0, 1500.0] {
        let st = MaterialState::at_temp_k(t);
        assert!(rel(hook.eval(&st).unwrap(), law.eval(&st, &[])) < 1e-12, "T = {t} K");
    }
}

#[test]
fn custom_source_and_kpi_are_evaluated_by_the_module() {
    let src = SourceHook::new(MODULE, &[1.0, 0.0, 0.4, 10.0, 0.5]).unwrap();
    // Gaussian q0 exp(-r^2 / (2 sigma^2)): r = 0.5 = sigma -> q0 exp(-1/2)
    let s = src.eval(0.0, [0.3, 0.4, 0.0], 300.0).unwrap();
    assert!(rel(s, 10.0 * (-0.5f64).exp()) < 1e-12, "{s}");
    assert!(rel(src.eval(0.0, [0.0; 3], 300.0).unwrap(), 10.0) < 1e-14);

    let kpi = KpiHook::new(MODULE, &[]).unwrap();
    let n = 2001;
    let t: Vec<f64> = (0..n).map(|i| i as f64 * 1e-3).collect();
    let y: Vec<f64> = t.iter().map(|t| (2.0 * std::f64::consts::PI * t).sin()).collect();
    let rms = kpi.eval(&t, &y).unwrap();
    assert!((rms - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-6, "RMS of two periods of a sine {rms}");
    assert!(kpi.eval(&t[..10], &y).is_err(), "mismatched series are rejected");
}
