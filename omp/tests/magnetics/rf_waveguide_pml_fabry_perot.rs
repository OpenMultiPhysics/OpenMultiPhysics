//! WR-90 TE10 cutoff, matched UPML return loss, dielectric-slab Fabry-Perot S11/S21,
//! and Touchstone `.s2p` export verification.

use omp::export::{TouchstoneFormat, TouchstoneFreqUnit};
use omp::pde::rf::{
    Polarization, WaveguideConfig, WaveguideRegion, deembed_to_dut, format_touchstone_s2p, slab_fabry_perot_exact,
    solve_waveguide_single, sweep_waveguide, wr90_te10_cutoff,
};

#[test]
fn wr90_te10_cutoff_matches_exact() {
    let fc = wr90_te10_cutoff();
    // Exact: c_0 / (2 * 0.02286) = 299792458 / 0.04572 = 6.557140376e9 Hz
    assert!((fc - 6.557_140_376e9).abs() / fc < 1e-6, "fc={fc}");
}

#[test]
fn empty_wr90_upml_matched_reflection_and_transmission() {
    let cfg = WaveguideConfig::wr90(0.060, 48, 16);
    let res = solve_waveguide_single(&cfg, 10.0e9).expect("solve empty wr90");
    let s11_db = 20.0 * res.s11.norm().max(1e-300).log10();
    let s21_mag = res.s21.norm();
    assert!(s11_db < -25.0, "expected UPML |S11| < -25 dB, got {s11_db:.2} dB");
    assert!((s21_mag - 1.0).abs() < 0.05, "expected lossless |S21| ~ 1, got {s21_mag}");
    let p_sum = res.s11.norm_sqr() + res.s21.norm_sqr();
    assert!(p_sum <= 1.0 + 1e-6, "passivity violated: |S11|^2+|S21|^2={p_sum}");
}

#[test]
fn dielectric_slab_fabry_perot_matches_analytic() {
    let length = 0.080;
    let nx_phys = 80;
    let ny = 24;
    let _dx = length / nx_phys as f64;
    let slab_len = 0.012;
    let x_slab_min = 0.032; // aligned with grid
    let x_slab_max = x_slab_min + slab_len;

    let mut cfg = WaveguideConfig::wr90(length, nx_phys, ny);
    cfg.regions.push(WaveguideRegion {
        x_min: x_slab_min,
        x_max: x_slab_max,
        y_min: 0.0,
        y_max: cfg.width,
        eps_r: 4.0,
        mu_r: 1.0,
        sigma_e: 0.0,
    });

    let freq = 10.0e9;
    let res = solve_waveguide_single(&cfg, freq).expect("solve dielectric slab");
    let d_p1_to_dut = x_slab_min - res.x_port1;
    let (s11_num, s21_num) = deembed_to_dut(res.s11, res.s21, res.beta_0, d_p1_to_dut, slab_len);
    let (s11_ex, s21_ex) = slab_fabry_perot_exact(freq, cfg.width, 1, slab_len, 4.0, 1.0, Polarization::TeEz);

    let err_s11 = (s11_num - s11_ex).norm();
    let err_s21 = (s21_num - s21_ex).norm();
    assert!(err_s11 < 0.035, "S11 Fabry-Perot mismatch: num={s11_num:?}, ex={s11_ex:?}, err={err_s11}");
    assert!(err_s21 < 0.035, "S21 Fabry-Perot mismatch: num={s21_num:?}, ex={s21_ex:?}, err={err_s21}");
    let p_sum = s11_num.norm_sqr() + s21_num.norm_sqr();
    assert!((p_sum - 1.0).abs() < 0.02, "energy sum={p_sum}");
}

#[test]
fn waveguide_sweep_and_touchstone_s2p_format() {
    let cfg = WaveguideConfig::wr90(0.050, 36, 12);
    let pts = sweep_waveguide(&cfg, &[8.0e9, 10.0e9, 12.0e9]).expect("sweep");
    assert_eq!(pts.len(), 3);
    let txt = format_touchstone_s2p(&pts, 50.0, TouchstoneFreqUnit::Ghz, TouchstoneFormat::Db);
    assert!(txt.contains("# GHZ S DB R 50"), "unexpected header: {txt}");
    assert!(txt.lines().filter(|l| !l.starts_with('!') && !l.starts_with('#')).count() == 3);
}


// Merged from magnetics/rf_waveguide_2d_component.rs
mod merged_rf_waveguide_2d_component {
    // Validation test for `rf_waveguide_2d` (2D frequency-domain EM waveguide with UPML & S-parameters).
    //
    // References: Pozar (2011), *Microwave Engineering*, Ch. 3–4; Jin (2014), Ch. 8–9.
    // Verifies zero validation issues, exact WR-90 TE10 cutoff frequency `c0 / (2 a) = 6.55714 GHz`,
    // empty-guide matched transmission (`|S11| < -35 dB`, `|S21| ~ 1`), dielectric-slab passivity
    // (`|S11|^2 + |S21|^2 ~ 1`), Fabry–Pérot analytical transmission agreement, and 2D field output.

    use crate::support::{curve, metric, single_comp_project};
    use omp::model::Value;
    use omp::pde::rf::{C0, WR90_WIDTH_M};
    use omp::pde::rf_topopt_comps::{RF_WAVEGUIDE_2D, defs, run_standalone, validate};

    #[test]
    fn rf_waveguide_2d_empty_and_dielectric_slab() {
        let comp_defs = defs();

        // 1. Default WR-90 guide with centered lossless dielectric slab (eps_r = 4, d = 10 mm)
        let p_slab = single_comp_project(&comp_defs, RF_WAVEGUIDE_2D, "Wr90Slab", &[("n_freq", Value::Int(7))]);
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
            r_slab.pde_fields.iter().any(|f| f.comp == "Wr90Slab" && f.field == "|E_z|")
                && r_slab.pde_fields.iter().any(|f| f.comp == "Wr90Slab" && f.field == "Re(E_z)"),
            "expected 2D TE E_z magnitude and real-part field outputs"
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
            &[("slab_length", Value::Num(0.0)), ("n_freq", Value::Int(3))],
        );
        let r_air = run_standalone(&p_air, 0).expect("WR-90 empty run");
        let mid_s11_db = metric(&r_air, "Wr90Air", "mid-band |S11|");
        let mid_s21_db = metric(&r_air, "Wr90Air", "mid-band |S21|");
        assert!(mid_s11_db < -35.0, "empty UPML waveguide reflection too high: {mid_s11_db:.2} dB");
        assert!(mid_s21_db.abs() < 0.1, "empty waveguide transmission loss too high: {mid_s21_db:.3} dB");
    }
}
