//! RF WR-90 UPML passivity, complex Wirtinger discrete adjoints, and acoustic muffler TopOpt.
//!
//! 1. **RF WR-90 UPML passivity & Fabry–Pérot lossless dielectric slab:**
//!    For a lossless X-band WR-90 waveguide ($a = 22.86\text{ mm}$, $\text{TE}_{10}$ mode at
//!    $f = 10\text{ GHz}$), energy conservation requires $|S_{11}|^2 + |S_{21}|^2 = 1$.
//!    With a full-height lossless dielectric slab of length $d_{\text{slab}}$ and relative
//!    permittivity $\varepsilon_r = 4.0$, the exact 1D waveguide Fabry–Pérot transmission is
//!    (Pozar, *Microwave Engineering*, 4th ed., §2.6):
//!    $$\beta_0 = \sqrt{k_0^2 - (\pi/a)^2}, \qquad \beta_1 = \sqrt{\varepsilon_r k_0^2 - (\pi/a)^2}, \qquad
//!      r = \frac{\beta_0 - \beta_1}{\beta_0 + \beta_1},$$
//!    $$|S_{21}|^2_{\text{exact}} = \frac{(1 - r^2)^2}{(1 - r^2)^2 + 4 r^2 \sin^2(\beta_1 d_{\text{slab}})}.$$
//!    Verifies UPML passivity within $2\times 10^{-3}$ for both empty guide and dielectric slab,
//!    and Fabry–Pérot $|S_{21}|^2$ within $3\%$ (Q4 spatial dispersion on 32×12 elements).
//! 2. **Complex Wirtinger discrete adjoint vs centered FD ($< 10^{-5}$):**
//!    Verifies $d|S_{21}|^2/d\bar{\rho}$ (and $d|S_{11}|^2/d\bar{\rho}$) for a lossy complex
//!    permittivity WR-90 waveguide (`eval_rf_single_frequency`) and $d|T|^2/d\bar{\rho}$ for a
//!    2D reactive acoustic duct muffler (`eval_acoustic_objective`) against centered FD ($h = 10^{-6}$).
//! 3. **10-iteration acoustic muffler optimization:**
//!    Runs `solve_acoustic_topopt` on `AcousticTopOptProblem::duct_muffler_2d(&[600.0], 0.60)` for
//!    10 MMA iterations and verifies Transmission Loss $\text{TL} = -10\log_{10}|T|^2$ increases
//!    strictly by $> 1.0\text{ dB}$ while respecting the solid volume bound.
//!
//! # References
//! * D. M. Pozar, *Microwave Engineering*, 4th ed., Wiley, 2011 (§2.6, §3.3).
//! * J.-M. Jin, *The Finite Element Method in Electromagnetics*, 3rd ed., Wiley, 2014 (Ch. 8–9).
//! * D. H. Brandwood, "A complex gradient operator and its application in adaptive array theory",
//!   *IEE Proc. F* 130(1):11–16, 1983.
//! * M. B. Dühring, J. S. Jensen, O. Sigmund, "Acoustic design by topology optimization",
//!   *J. Sound Vib.* 317(3–5):557–575, 2008.

use std::f64::consts::PI;

use crate::common::measure;
use omp::pde::rf::C0;
use omp::topopt::{
    AcousticTopOptProblem, RfTopOptProblem, SparseComplexCache, WaveFilterKind, eval_acoustic_objective,
    eval_rf_single_frequency, solve_acoustic_topopt,
};

fn count_rf_design_elems(prob: &RfTopOptProblem) -> (usize, usize) {
    let dx = prob.length / prob.nx_phys as f64;
    let dy = prob.width / prob.ny_phys as f64;
    let mut count = 0usize;
    let mut x_cols = 0usize;
    for ix in 0..prob.nx_phys {
        let xc = (ix as f64 + 0.5) * dx;
        let mut col_hit = false;
        for iy in 0..prob.ny_phys {
            let yc = (iy as f64 + 0.5) * dy;
            if xc >= prob.design_box[0]
                && xc <= prob.design_box[1]
                && yc >= prob.design_box[2]
                && yc <= prob.design_box[3]
            {
                count += 1;
                col_hit = true;
            }
        }
        if col_hit {
            x_cols += 1;
        }
    }
    (count, x_cols)
}

fn count_acoustic_design_elems(prob: &AcousticTopOptProblem) -> usize {
    let dx = prob.length / prob.nx_phys as f64;
    let dy = prob.height / prob.ny_phys as f64;
    let in_boxes = |xc: f64, yc: f64, boxes: &[[f64; 4]]| {
        boxes.iter().any(|b| xc >= b[0] && xc <= b[1] && yc >= b[2] && yc <= b[3])
    };
    let mut count = 0usize;
    for ix in 0..prob.nx_phys {
        let xc = (ix as f64 + 0.5) * dx;
        for iy in 0..prob.ny_phys {
            let yc = (iy as f64 + 0.5) * dy;
            if in_boxes(xc, yc, &prob.design_boxes) && !in_boxes(xc, yc, &prob.passive_air_boxes) {
                count += 1;
            }
        }
    }
    count
}

#[test]
fn rf_wr90_upml_passivity_and_fabry_perot_slab() {
    let freq_hz = 10.0e9_f64;
    let mut prob = RfTopOptProblem::wr90_bandpass_filter(&[freq_hz], &[]);
    prob.nx_phys = 32;
    prob.ny_phys = 12;
    prob.eps_void = 1.0;
    prob.eps_solid = 4.0;
    prob.loss_imag = 0.0;
    let dx = prob.length / prob.nx_phys as f64;
    prob.design_box = [10.0 * dx, 20.0 * dx, 0.0, prob.width];

    let (n_des, n_x_cols) = count_rf_design_elems(&prob);
    let mut cache = SparseComplexCache::new();

    // 1. Empty waveguide: |S21|^2 ~ 1, |S11|^2 ~ 0, passivity |S11|^2 + |S21|^2 ~ 1.
    let ev_empty =
        eval_rf_single_frequency(&prob, &vec![0.0; n_des], freq_hz, false, &mut cache).expect("empty WR-90 solve");
    let p_empty = ev_empty.sample.s11_sq + ev_empty.sample.s21_sq;
    assert!((p_empty - 1.0).abs() < 1e-3, "empty WR-90 UPML passivity violated: |S11|^2 + |S21|^2 = {p_empty:.6}");
    assert!(
        ev_empty.sample.s21_sq > 0.998 && ev_empty.sample.s11_sq < 2e-3,
        "empty WR-90 expected full transmission: |S21|^2={:.6}, |S11|^2={:.6}",
        ev_empty.sample.s21_sq,
        ev_empty.sample.s11_sq
    );

    // 2. Lossless dielectric slab (eps_r = 4.0): passivity and Fabry-Perot transmission.
    let ev_slab = eval_rf_single_frequency(&prob, &vec![1.0; n_des], freq_hz, false, &mut cache)
        .expect("dielectric slab WR-90 solve");
    let p_slab = ev_slab.sample.s11_sq + ev_slab.sample.s21_sq;
    assert!(
        (p_slab - 1.0).abs() < 2e-3,
        "lossless dielectric slab UPML passivity violated: |S11|^2 + |S21|^2 = {p_slab:.6}"
    );

    let d_slab = n_x_cols as f64 * dx;
    let k0 = 2.0 * PI * freq_hz / C0;
    let kc = PI / prob.width;
    let beta0 = (k0 * k0 - kc * kc).sqrt();
    let beta1 = (prob.eps_solid * k0 * k0 - kc * kc).sqrt();
    let r_if = (beta0 - beta1) / (beta0 + beta1);
    let r2 = r_if * r_if;
    let s = (beta1 * d_slab).sin();
    let t2_exact = (1.0 - r2).powi(2) / ((1.0 - r2).powi(2) + 4.0 * r2 * s * s);
    // 3% tolerance justified by Q4 numerical dispersion in eps_r = 4 (~9 elements per guided wavelength).
    let t2_err = (ev_slab.sample.s21_sq - t2_exact).abs();
    assert!(
        t2_err < 0.03,
        "WR-90 Fabry-Perot |S21|^2={:.5} vs exact={:.5} (abs err={t2_err:.4e})",
        ev_slab.sample.s21_sq,
        t2_exact
    );
}

#[test]
fn complex_wirtinger_adjoints_rf_and_acoustic_match_fd() {
    let h = 1e-6_f64;

    // 1. RF WR-90 complex dielectric Wirtinger adjoint for |S21|^2 and |S11|^2.
    let freq_rf = 10.0e9_f64;
    let mut rf_prob = RfTopOptProblem::wr90_bandpass_filter(&[freq_rf], &[]);
    rf_prob.nx_phys = 24;
    rf_prob.ny_phys = 8;
    rf_prob.eps_solid = 6.0;
    rf_prob.loss_imag = 0.15;
    let dx_rf = rf_prob.length / rf_prob.nx_phys as f64;
    rf_prob.design_box = [6.0 * dx_rf, 16.0 * dx_rf, 0.0, rf_prob.width];
    let (n_rf, _) = count_rf_design_elems(&rf_prob);
    let rho_rf: Vec<f64> = (0..n_rf).map(|i| 0.20 + 0.65 * ((0.53 * i as f64 + 0.2).sin().abs())).collect();

    let mut cache_rf = SparseComplexCache::new();
    let rf_base =
        eval_rf_single_frequency(&rf_prob, &rho_rf, freq_rf, true, &mut cache_rf).expect("RF Wirtinger adjoint eval");

    let rf_probes = [0usize, n_rf / 5, 2 * n_rf / 5, 3 * n_rf / 5, 4 * n_rf / 5, n_rf - 1];
    for &k in &rf_probes {
        let mut rp = rho_rf.clone();
        let mut rm = rho_rf.clone();
        rp[k] += h;
        rm[k] -= h;
        let ep = eval_rf_single_frequency(&rf_prob, &rp, freq_rf, false, &mut cache_rf).unwrap();
        let em = eval_rf_single_frequency(&rf_prob, &rm, freq_rf, false, &mut cache_rf).unwrap();

        let fd_21 = (ep.sample.s21_sq - em.sample.s21_sq) / (2.0 * h);
        let adj_21 = rf_base.d_s21_sq_d_rho[k];
        let rel_21 = (adj_21 - fd_21).abs() / fd_21.abs().max(adj_21.abs()).max(1e-10);
        assert!(rel_21 < 1e-5, "RF d|S21|^2/drho[{k}] mismatch: adj={adj_21:.8e}, fd={fd_21:.8e}, rel={rel_21:.2e}");

        let fd_11 = (ep.sample.s11_sq - em.sample.s11_sq) / (2.0 * h);
        let adj_11 = rf_base.d_s11_sq_d_rho[k];
        let rel_11 = (adj_11 - fd_11).abs() / fd_11.abs().max(adj_11.abs()).max(1e-10);
        assert!(rel_11 < 1e-5, "RF d|S11|^2/drho[{k}] mismatch: adj={adj_11:.8e}, fd={fd_11:.8e}, rel={rel_11:.2e}");
    }

    // 2. Acoustic muffler |T|^2 Wirtinger discrete adjoint.
    let mut ac_prob = AcousticTopOptProblem::duct_muffler_2d(&[600.0], 0.55);
    ac_prob.nx_phys = 22;
    ac_prob.ny_phys = 8;
    let dx_ac = ac_prob.length / ac_prob.nx_phys as f64;
    ac_prob.design_boxes = vec![[6.0 * dx_ac, 15.0 * dx_ac, 0.0, ac_prob.height]];
    ac_prob.passive_air_boxes = vec![[6.0 * dx_ac, 15.0 * dx_ac, 0.30 * ac_prob.height, 0.70 * ac_prob.height]];
    let n_ac = count_acoustic_design_elems(&ac_prob);
    let mut cache_ac = SparseComplexCache::new();

    // Empty acoustic duct passivity check: |T|^2 ~ 1, |R|^2 + |T|^2 ~ 1.
    let ac_empty =
        eval_acoustic_objective(&ac_prob, &vec![0.0; n_ac], false, &mut cache_ac).expect("empty acoustic duct solve");
    let r_sq = ac_empty.samples[0].reflection.unwrap().norm_sqr();
    let t_sq = ac_empty.samples[0].transmission.unwrap().norm_sqr();
    assert!(
        (r_sq + t_sq - 1.0).abs() < 2e-3 && t_sq > 0.995,
        "empty acoustic duct expected lossless plane-wave passivity: |R|^2={r_sq:.6}, |T|^2={t_sq:.6}"
    );

    let rho_ac: Vec<f64> = (0..n_ac).map(|i| 0.20 + 0.65 * ((0.47 * i as f64 + 0.35).sin().abs())).collect();
    let ac_base =
        eval_acoustic_objective(&ac_prob, &rho_ac, true, &mut cache_ac).expect("acoustic Wirtinger adjoint eval");

    let ac_probes = [0usize, n_ac / 5, 2 * n_ac / 5, 3 * n_ac / 5, 4 * n_ac / 5, n_ac - 1];
    for &k in &ac_probes {
        let mut rp = rho_ac.clone();
        let mut rm = rho_ac.clone();
        rp[k] += h;
        rm[k] -= h;
        let ep = eval_acoustic_objective(&ac_prob, &rp, false, &mut cache_ac).unwrap();
        let em = eval_acoustic_objective(&ac_prob, &rm, false, &mut cache_ac).unwrap();
        let fd = (ep.objective - em.objective) / (2.0 * h);
        let adj = ac_base.grad_rho_bar[k];
        let rel = (adj - fd).abs() / fd.abs().max(adj.abs()).max(1e-10);
        assert!(rel < 1e-5, "Acoustic d|T|^2/drho[{k}] mismatch: adj={adj:.8e}, fd={fd:.8e}, rel={rel:.2e}");
    }
}

#[test]
fn acoustic_muffler_10_iter_increases_transmission_loss() {
    let mut prob = AcousticTopOptProblem::duct_muffler_2d(&[600.0], 0.60);
    prob.nx_phys = 24;
    prob.ny_phys = 8;
    let dx = prob.length / prob.nx_phys as f64;
    prob.design_boxes = vec![[6.0 * dx, 18.0 * dx, 0.0, prob.height]];
    prob.passive_air_boxes = vec![[6.0 * dx, 18.0 * dx, 0.30 * prob.height, 0.70 * prob.height]];
    prob.opt.filter = WaveFilterKind::Cone { r_min: 1.5 * dx };
    prob.opt.max_iter = 10;

    let res = solve_acoustic_topopt(&prob).expect("10-iteration acoustic muffler TopOpt");
    assert!(!res.objective_history.is_empty(), "expected non-empty optimization history");
    let t2_init = res.objective_history[0];
    let t2_final = res.objective;
    // Both TL values come from the same result field (initial and final frequency sample), so the gain compares
    // like with like; a missing `tl_db` is a failure, not a reason to fall back to the objective.
    let tl_init_db = res.initial_samples[0].tl_db.expect("duct muffler initial sample must carry tl_db");
    let tl_final_db = res.samples[0].tl_db.expect("duct muffler final sample must carry tl_db");

    // The reported TL is -10 log10 |T|^2 of the complex transmission of the same sample (rounding-level identity), and for the
    // final design, at the single frequency (600 Hz, unit weight), it equals the optimised objective. `objective_history[0]`
    // is the objective after the first MMA step (post-step evaluation), not at the initial design, so it is not a reference
    // for the initial sample.
    let tl_from_t = |s: &omp::topopt::AcousticFreqSample| -10.0 * s.transmission.expect("transmission").norm_sqr().log10();
    let tl_init_t = tl_from_t(&res.initial_samples[0]);
    let tl_final_t = tl_from_t(&res.samples[0]);
    let tl_from_obj_final = -10.0 * t2_final.log10();
    measure("tl_field_vs_transmission_init_db", tl_init_db, tl_init_t);
    measure("tl_field_vs_transmission_final_db", tl_final_db, tl_final_t);
    measure("tl_field_vs_objective_final_db", tl_final_db, tl_from_obj_final);
    assert!(
        (tl_init_db - tl_init_t).abs() < 1e-9 && (tl_final_db - tl_final_t).abs() < 1e-9,
        "TL field vs -10 log10 |T|^2: initial {tl_init_db} vs {tl_init_t} dB, final {tl_final_db} vs {tl_final_t} dB"
    );
    assert!(
        (tl_final_db - tl_from_obj_final).abs() < 1e-6,
        "final TL {tl_final_db} dB vs -10 log10(objective) {tl_from_obj_final} dB"
    );
    assert!(t2_final < t2_init, "10-iter acoustic muffler did not reduce |T|^2: {t2_init:.5} -> {t2_final:.5}");
    assert!(
        tl_final_db > tl_init_db + 1.0,
        "10-iter acoustic muffler TL gain < 1.0 dB: {tl_init_db:.2} dB -> {tl_final_db:.2} dB"
    );
    assert!(res.volume_fraction <= 0.605, "muffler solid volume fraction {:.4} exceeded 0.60", res.volume_fraction);
}
