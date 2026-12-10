//! Validation test for `rf_waveguide_2d` (2D frequency-domain EM waveguide with UPML & S-parameters).
//!
//! References: Pozar (2011), *Microwave Engineering*, Ch. 3–4; Jin (2014), Ch. 8–9.
//! Verifies zero validation issues, exact WR-90 TE10 cutoff frequency `c0 / (2 a) = 6.55714 GHz`,
//! empty-guide matched transmission (`|S11| < -35 dB`, `|S21| ~ 1`), dielectric-slab passivity
//! (`|S11|^2 + |S21|^2 ~ 1`), Fabry–Pérot analytical transmission agreement, and 2D field output.

use crate::support::{curve, metric, single_comp_project};
use omp::model::Value;
use omp::pde::rf::{C0, WR90_WIDTH_M};
use omp::pde::rf_topopt_comps::{RF_WAVEGUIDE_2D, defs, run_standalone, validate};

#[test]
fn rf_waveguide_2d_empty_and_dielectric_slab() {
    let comp_defs = defs();

    // 1. Default WR-90 guide with centered lossless dielectric slab (eps_r = 4, d = 10 mm)
    let p_slab = single_comp_project(
        &comp_defs,
        RF_WAVEGUIDE_2D,
        "Wr90Slab",
        &[("n_freq", Value::Int(7))],
    );
    let mut issues = Vec::new();
    validate(&p_slab, &mut issues);
    assert!(issues.is_empty(), "expected 0 validation issues, got {issues:?}");

    let r_slab = run_standalone(&p_slab, 0).expect("WR-90 slab run");
    let s11 = curve(&r_slab, "Wr90Slab", "|S11| (dB)");
    let s21 = curve(&r_slab, "Wr90Slab", "|S21| (dB)");
    let pass = curve(&r_slab, "Wr90Slab", "|S11|^2 + |S21|^2");
    assert_eq!(s11.x.len(), 7);
    assert_eq!(s21.y.len(), 7);
    assert_eq!(pass.y.len(), 7);
    assert!(
        r_slab.fields.iter().any(|f| f.comp == "Wr90Slab" && f.name == "electric field E_z"),
        "expected 2D complex E_z field output"
    );

    // Exact analytical TE10 cutoff frequency
    let fc_exact = C0 / (2.0 * WR90_WIDTH_M);
    let fc = metric(&r_slab, "Wr90Slab", "cutoff frequency");
    assert!((fc - fc_exact).abs() / fc_exact < 1e-12, "TE10 cutoff {fc} != {fc_exact}");

    // Lossless passivity |S11|^2 + |S21|^2 ~= 1.0 across sweep (<= 3% discretization/PML tolerance)
    for (&f, &psum) in pass.x.iter().zip(&pass.y) {
        assert!(
            (psum - 1.0).abs() < 0.03,
            "passivity deviation at f = {:.2} GHz: |S11|^2 + |S21|^2 = {psum:.5}",
            f * 1e-9
        );
    }

    // Mid-band (10 GHz) Fabry-Perot analytical |S21| agreement (<= 3% on 48x12 P1 grid)
    let s21_err = metric(&r_slab, "Wr90Slab", "analytic |S21| error (mid-band)");
    assert!(s21_err < 0.03, "mid-band Fabry-Perot |S21| error too large: {s21_err:.4}");

    // 2. Empty air-filled WR-90 guide: near-zero reflection & unity transmission
    let p_air = single_comp_project(
        &comp_defs,
        RF_WAVEGUIDE_2D,
        "Wr90Air",
        &[
            ("slab_length", Value::Num(0.0)),
            ("n_freq", Value::Int(3)),
        ],
    );
    let r_air = run_standalone(&p_air, 0).expect("WR-90 empty run");
    let mid_s11_db = metric(&r_air, "Wr90Air", "mid-band |S11|");
    let mid_s21_db = metric(&r_air, "Wr90Air", "mid-band |S21|");
    assert!(mid_s11_db < -35.0, "empty UPML waveguide reflection too high: {mid_s11_db:.2} dB");
    assert!(mid_s21_db.abs() < 0.1, "empty waveguide transmission loss too high: {mid_s21_db:.3} dB");
}
