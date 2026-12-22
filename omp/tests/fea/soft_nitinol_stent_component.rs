//! Validation test for `soft_nitinol_stent` (superelastic Nitinol vascular stent radial deployment).
//!
//! Independent references:
//! - T. Duerig, A. Pelton & D. Stockel, "An overview of nitinol medical applications,"
//!   *Mater. Sci. Eng. A* 273–275, 149–160 (1999), Fig. 2 (medical NiTi at 37 °C: loading upper
//!   plateau 340–500 MPa, unloading lower plateau 140–250 MPa, zero residual strain above A_f).
//! - F. Auricchio & R. L. Taylor, *Comput. Methods Appl. Mech. Eng.* 143, 175–194 (1997);
//!   L. C. Brinson, *J. Intell. Mater. Syst. Struct.* 4, 229–242 (1993) (thermodynamic loop
//!   dissipation W_diss = oint sigma d(eps) and Clausius–Clapeyron plateau scaling).
//! - K. Maleckis et al., *J. Mech. Behav. Biomed. Mater.* 75, 160–168 (2017) (vascular stent
//!   radial contact pressure p_r = F_rad / (pi D L) and RRF > COF deployment hysteresis).

use crate::support::{curve, metric, single_comp_project};
use omp::soft::cavity_link::{SOFT_NITINOL_STENT, defs, run_standalone, validate};
use std::f64::consts::PI;

// Independent closed form for the stent's uniaxial loop at its default material: E_A = 60 GPa, E_M = 28 GPa,
// eps_L = 0.05, M_s = 265 K, M_f = 245 K, A_s = 278 K, A_f = 292 K, C_M = C_A = 7 MPa/K, T = 310.15 K.
// Clausius-Clapeyron thresholds (Auricchio & Taylor 1997): sigma_s^AM = C (T - M_s) = 316.05 MPa,
// sigma_f^AM = C (T - M_f) = 456.05 MPa, sigma_f^MA = C (T - A_f) = 127.05 MPa, sigma_s^MA = C (T - A_s) = 225.05 MPa.
// On a transformation branch sigma = s0 + d xi and eps = eps_L xi + sigma [(1 - xi)/E_A + xi/E_M], a quadratic in xi.
const NI_EA: f64 = 60.0e9;
const NI_EM: f64 = 28.0e9;
const NI_EPS_L: f64 = 0.05;
const NI_S_AM: f64 = 316.05e6;
const NI_F_AM: f64 = 456.05e6;
const NI_F_MA: f64 = 127.05e6;
const NI_S_MA: f64 = 225.05e6;

/// Unclamped martensite fraction on a branch `sigma = s0 + d * xi` at strain `eps`.
fn ni_xi(eps: f64, s0: f64, d: f64) -> f64 {
    let k = 1.0 / NI_EM - 1.0 / NI_EA;
    let (qa, qb, qc) = (d * k, NI_EPS_L + d / NI_EA + s0 * k, s0 / NI_EA - eps);
    (-qb + (qb * qb - 4.0 * qa * qc).sqrt()) / (2.0 * qa)
}

/// Loading stress and martensite fraction at strain `eps` (elastic austenite, then the forward plateau).
fn ni_load(eps: f64) -> (f64, f64) {
    if eps <= NI_S_AM / NI_EA {
        return (eps * NI_EA, 0.0);
    }
    let xi = ni_xi(eps, NI_S_AM, NI_F_AM - NI_S_AM);
    if xi >= 1.0 {
        return ((eps - NI_EPS_L) * NI_EM, 1.0); // fully transformed martensite, elastic
    }
    (NI_S_AM + (NI_F_AM - NI_S_AM) * xi, xi)
}

/// Unloading stress at strain `eps` after loading to a state with martensite fraction `xi_peak`.
fn ni_unload(eps: f64, xi_peak: f64) -> f64 {
    let s_el = (eps - NI_EPS_L * xi_peak) / ((1.0 - xi_peak) / NI_EA + xi_peak / NI_EM);
    if s_el >= NI_F_MA + (NI_S_MA - NI_F_MA) * xi_peak {
        return s_el;
    }
    let xi = ni_xi(eps, NI_F_MA, NI_S_MA - NI_F_MA);
    if xi <= 0.0 { eps * NI_EA } else { NI_F_MA + (NI_S_MA - NI_F_MA) * xi }
}

#[test]
fn soft_nitinol_stent_crimp_deploy_hysteresis() {
    let comp_defs = defs();
    let p = single_comp_project(&comp_defs, SOFT_NITINOL_STENT, "NiTiStent", &[]);
    let mut issues = Vec::new();
    validate(&p, &mut issues);
    assert!(issues.is_empty(), "expected 0 validation issues, got {issues:?}");

    let r = run_standalone(&p, 0).expect("Nitinol stent run");
    let rrf = curve(&r, "NiTiStent", "RRF radial force (crimp)");
    let cof = curve(&r, "NiTiStent", "COF radial force (deploy)");
    let p_cof = curve(&r, "NiTiStent", "COF radial pressure (deploy)");
    let xi = curve(&r, "NiTiStent", "outer fiber martensite fraction");
    let loop_c = curve(&r, "NiTiStent", "uniaxial stress-strain loop");
    assert_eq!(rrf.x.len(), 31);
    assert_eq!(cof.x.len(), 31);
    assert_eq!(p_cof.y.len(), 31);
    assert_eq!(xi.y.len(), 31);
    assert!(loop_c.x.len() > 20);

    // 1. Independent published medical-grade NiTi 37 C uniaxial superelastic envelope
    //    (Duerig, Pelton & Stockel 1999, Mater. Sci. Eng. A 273-275, Fig. 2):
    //    Check the emitted stress-strain loop directly at ~3% strain on loading & unloading branches.
    let n_half = (loop_c.x.len() - 1) / 2;
    let load_idx = (1..=n_half).min_by(|&a, &b| (loop_c.x[a] - 0.03).abs().total_cmp(&(loop_c.x[b] - 0.03).abs())).unwrap();
    let unload_idx = (n_half..loop_c.x.len())
        .min_by(|&a, &b| (loop_c.x[a] - 0.03).abs().total_cmp(&(loop_c.x[b] - 0.03).abs()))
        .unwrap();
    let sig_load_3pct = loop_c.y[load_idx];
    let sig_unload_3pct = loop_c.y[unload_idx];
    assert!(
        sig_load_3pct > 340.0e6 && sig_load_3pct < 500.0e6,
        "NiTi 37 C loading stress at ~3% strain ({:.1} MPa) outside published [340, 500] MPa",
        sig_load_3pct * 1e-6
    );
    assert!(
        sig_unload_3pct > 140.0e6 && sig_unload_3pct < 250.0e6,
        "NiTi 37 C unloading stress at ~3% strain ({:.1} MPa) outside published [140, 250] MPa",
        sig_unload_3pct * 1e-6
    );
    assert!(sig_load_3pct > 1.5 * sig_unload_3pct, "expected >=1.5x superelastic plateau hysteresis ratio");

    // The same two stresses from the closed form above (the published ranges are only a sanity band of the physical
    // material and would admit a 40 % change of the model's plateau stress). The unloading branch starts from the
    // martensite fraction reached at the peak strain of the emitted loop.
    let eps_peak = loop_c.x.iter().copied().fold(0.0_f64, f64::max);
    let (_, xi_peak_ref) = ni_load(eps_peak);
    let sig_load_ref = ni_load(loop_c.x[load_idx]).0;
    let sig_unload_ref = ni_unload(loop_c.x[unload_idx], xi_peak_ref);
    assert!(
        (sig_load_3pct - sig_load_ref).abs() / sig_load_ref < 1e-4,
        "loading stress at eps = {:.5}: {:.3} MPa vs closed form {:.3} MPa",
        loop_c.x[load_idx],
        sig_load_3pct * 1e-6,
        sig_load_ref * 1e-6
    );
    assert!(
        (sig_unload_3pct - sig_unload_ref).abs() / sig_unload_ref < 1e-4,
        "unloading stress at eps = {:.5}: {:.3} MPa vs closed form {:.3} MPa",
        loop_c.x[unload_idx],
        sig_unload_3pct * 1e-6,
        sig_unload_ref * 1e-6
    );

    // 2. Independent thermodynamic loop-area identity: W_diss == oint sigma d(eps) integrated directly
    //    from the emitted uniaxial stress-strain curve, and lies in published NiTi hysteresis range (~8-18 MJ/m^3).
    let w_diss = metric(&r, "NiTiStent", "superelastic loop dissipation");
    let mut w_area = 0.0_f64;
    for i in 1..loop_c.x.len() {
        w_area += 0.5 * (loop_c.y[i - 1] + loop_c.y[i]) * (loop_c.x[i] - loop_c.x[i - 1]);
    }
    assert!(
        (w_diss - w_area).abs() / w_area.max(1.0) < 1e-9,
        "reported W_diss {:.4e} != integrated loop area {:.4e} J/m^3",
        w_diss,
        w_area
    );
    assert!(
        w_diss > 8.0e6 && w_diss < 18.0e6,
        "medical NiTi complete-loop dissipation {:.2} MJ/m^3 outside [8, 18] MJ/m^3",
        w_diss * 1e-6
    );

    // Plateau onset metrics sit inside published medical NiTi 37 C ranges
    let sig_am = metric(&r, "NiTiStent", "forward plateau stress");
    let sig_ma = metric(&r, "NiTiStent", "reverse plateau stress");
    // Onset stresses are the Clausius-Clapeyron thresholds C (T - M_s) = 316.05 MPa and C (T - A_s) = 225.05 MPa.
    assert!((sig_am - NI_S_AM).abs() < 1.0e3, "forward onset stress {:.3} MPa vs 316.05 MPa", sig_am * 1e-6);
    assert!((sig_ma - NI_S_MA).abs() < 1.0e3, "reverse onset stress {:.3} MPa vs 225.05 MPa", sig_ma * 1e-6);
    assert!(sig_am > 280.0e6 && sig_am < 450.0e6, "forward onset stress {:.1} MPa", sig_am * 1e-6);
    assert!(sig_ma > 150.0e6 && sig_ma < 280.0e6 && sig_am > sig_ma, "reverse onset stress {:.1} MPa", sig_ma * 1e-6);

    // 3. Stent radial pressure geometric identity p_r = F_rad / (pi * D * L) at every diameter point
    let l_stent = 0.025;
    for i in 0..cof.x.len() {
        let p_expected = cof.y[i] / (PI * cof.x[i] * l_stent);
        assert!(
            (p_cof.y[i] - p_expected).abs() <= 1e-6 * p_expected.abs().max(1.0),
            "radial pressure at D={:.4} m: {:.2} Pa vs F/(pi D L)={:.2} Pa",
            cof.x[i],
            p_cof.y[i],
            p_expected
        );
    }

    // Superelastic martensite transformation & positive RRF > COF hysteresis
    let xi_peak = metric(&r, "NiTiStent", "peak martensite fraction");
    let rrf_mid = metric(&r, "NiTiStent", "RRF at mid-diameter");
    let cof_mid = metric(&r, "NiTiStent", "COF at mid-diameter");
    assert!(xi_peak > 0.5, "expected substantial martensite transformation during crimping, got xi_peak = {xi_peak}");
    assert!(cof_mid > 0.0 && rrf_mid > cof_mid, "expected RRF ({rrf_mid}) > COF ({cof_mid}) > 0");

    // Complete superelastic shape recovery at D_nom (T = 310.15 K > A_f = 292 K)
    let f_recovered = *cof.y.last().unwrap();
    assert!(f_recovered.abs() < 1e-9, "stent must fully recover to zero force at D_nom above A_f, got {f_recovered} N");
}


// Merged from fea/soft_pneumatic_nitinol_fsi.rs
mod merged_nitinol_and_womersley {
    use num_complex::Complex64;
    use omp::soft::nitinol::{NitinolParams, NitinolStent, simulate_uniaxial_cycle};
    use omp::soft::pulsatile_fsi::{ArterialSegmentFsi, womersley_harmonic};

    #[test]
    fn nitinol_superelastic_hysteresis_and_stent_cof_rrf() {
        // 1. Independent published uniaxial superelastic benchmark:
        //    Auricchio & Taylor (1997), Comput. Methods Appl. Mech. Eng. 143, 175–194, Sec. 4.1:
        //    E = 53 GPa, eps_L = 0.07, sigma_s^AM = 520 MPa, sigma_f^AM = 600 MPa,
        //    sigma_s^MA = 300 MPa, sigma_f^MA = 200 MPa (loaded to 8.5% strain and unloaded to 0).
        //    Closed-form complete-loop dissipated energy density for E_A = E_M:
        //      W_diss = 0.5 * (sigma_s^AM + sigma_f^AM - sigma_s^MA - sigma_f^MA) * eps_L = 21.70 MJ/m^3.
        let at97 = NitinolParams {
            e_a_pa: 53.0e9,
            e_m_pa: 53.0e9,
            eps_l: 0.07,
            m_f_k: 240.0,
            m_s_k: 248.0,
            a_s_k: 270.0,
            a_f_k: 280.0,
            c_m_pa_per_k: 10.0e6,
            c_a_pa_per_k: 10.0e6,
        };
        let (eps_at, sig_at, xi_at, w_at) = simulate_uniaxial_cycle(&at97, 0.085, 300.0, 200);
        // Elastic austenite branch at eps = 0.425% (step 10): sigma = E * eps = 225.25 MPa, xi = 0
        assert!((sig_at[10] - 53.0e9 * eps_at[10]).abs() / sig_at[10] < 1e-6);
        assert!(xi_at[10] < 1e-12);
        // Forward transformation plateau at eps = 4.25% (step 100): sigma in (520, 600) MPa (~556.6 MPa)
        assert!(
            (sig_at[100] - 556.57e6).abs() / 556.57e6 < 2e-3,
            "Auricchio-Taylor 1997 forward plateau at 4.25% strain: {:.2} MPa vs 556.57 MPa",
            sig_at[100] * 1e-6
        );
        // Fully transformed martensite peak at eps = 8.5% (step 200): sigma = E * (0.085 - 0.07) = 795 MPa
        assert!((xi_at[200] - 1.0).abs() < 1e-12);
        assert!(
            (sig_at[200] - 795.0e6).abs() / 795.0e6 < 1e-6,
            "Auricchio-Taylor 1997 peak stress {:.2} MPa vs 795.0 MPa",
            sig_at[200] * 1e-6
        );
        // Reverse unloading plateau at eps = 4.25% (step 300): sigma in (200, 300) MPa (~253.9 MPa)
        assert!(
            (sig_at[300] - 253.87e6).abs() / 253.87e6 < 2e-3,
            "Auricchio-Taylor 1997 reverse plateau at 4.25% strain: {:.2} MPa vs 253.87 MPa",
            sig_at[300] * 1e-6
        );
        // Complete thermodynamic loop dissipation W_diss = 21.70 MJ/m^3
        assert!(
            (w_at - 21.70e6).abs() / 21.70e6 < 1e-3,
            "Auricchio-Taylor 1997 loop dissipation {:.4} MJ/m^3 vs exact 21.70 MJ/m^3",
            w_at * 1e-6
        );
        assert!(xi_at.last().unwrap().abs() < 1e-12 && sig_at.last().unwrap().abs() < 1e-3);

        // 2. Medical-grade NiTi at 37 C (Duerig, Pelton & Stockel 1999, Mater. Sci. Eng. A 273-275, Fig. 2):
        //    Upper loading plateau ~350-500 MPa, lower unloading plateau ~150-250 MPa at ~3% strain,
        //    complete zero-strain elastic recovery upon full unloading above Af.
        let params = NitinolParams::default();
        let temp_k = 310.15; // 37 C > Af (292 K)
        let (eps, sig, xi, w_diss) = simulate_uniaxial_cycle(&params, 0.055, temp_k, 100);

        // Loop must close cleanly back to zero strain & austenite upon full unloading
        assert!(eps.last().unwrap().abs() < 1e-12);
        assert!(xi.last().unwrap().abs() < 1e-12, "residual martensite xi={}", xi.last().unwrap());
        assert!(sig.last().unwrap().abs() < 1e-3);
        assert!(
            w_diss > 7.0e6 && w_diss < 14.0e6,
            "expected medical NiTi 37 C hysteresis W_diss in [7, 14] MJ/m^3, got {:.3} MJ/m^3",
            w_diss * 1e-6
        );

        // Mid-loop (eps ~ 3.03%): loading plateau ~375 MPa in [340, 480] MPa; unloading ~177 MPa in [140, 240] MPa
        assert!(
            sig[55] > 340.0e6 && sig[55] < 480.0e6,
            "medical NiTi 37 C loading plateau {:.1} MPa outside published [340, 480] MPa",
            sig[55] * 1e-6
        );
        assert!(
            sig[145] > 140.0e6 && sig[145] < 240.0e6,
            "medical NiTi 37 C unloading plateau {:.1} MPa outside published [140, 240] MPa",
            sig[145] * 1e-6
        );
        assert!(sig[55] > sig[145], "forward plateau {} <= reverse plateau {}", sig[55], sig[145]);

        // Independent plateau reference for the default medical parameter set (E_A = 60 GPa, E_M = 28 GPa, eps_L = 0.05,
        // M_s = 265 K, M_f = 245 K, A_s = 278 K, A_f = 292 K, C_M = C_A = 7 MPa/K) at T = 310.15 K.
        // Clausius-Clapeyron thresholds (Auricchio & Taylor 1997): sigma_s^AM = C (T - M_s) = 316.05 MPa,
        // sigma_f^AM = C (T - M_f) = 456.05 MPa, sigma_f^MA = C (T - A_f) = 127.05 MPa,
        // sigma_s^MA = C (T - A_s) = 225.05 MPa.
        // On a transformation branch sigma = sigma_0 + D xi (linear in xi) and the strain is
        // eps = eps_L xi + sigma [(1 - xi)/E_A + xi/E_M], a quadratic a xi^2 + b xi + c = 0 in xi with
        // a = D (1/E_M - 1/E_A), b = eps_L + D/E_A + sigma_0 (1/E_M - 1/E_A), c = sigma_0/E_A - eps.
        let (ea, em, eps_l) = (60.0e9_f64, 28.0e9_f64, 0.05_f64);
        let cc = 7.0e6_f64;
        let (s_am, f_am) = (cc * (temp_k - 265.0), cc * (temp_k - 245.0));
        let (f_ma, s_ma) = (cc * (temp_k - 292.0), cc * (temp_k - 278.0));
        assert!((s_am - 316.05e6).abs() < 1.0 && (f_ma - 127.05e6).abs() < 1.0, "thresholds {s_am} {f_ma}");
        let xi_branch = |eps: f64, s0: f64, d: f64| -> f64 {
            let k = 1.0 / em - 1.0 / ea;
            let (qa, qb, qc) = (d * k, eps_l + d / ea + s0 * k, s0 / ea - eps);
            (-qb + (qb * qb - 4.0 * qa * qc).sqrt()) / (2.0 * qa) // unclamped root; callers clamp to [0, 1]
        };
        let eps_mid = 0.055 * 55.0 / 100.0; // strain of samples 55 (loading) and 145 (unloading)
        assert!((eps[55] - eps_mid).abs() < 1e-12 && (eps[145] - eps_mid).abs() < 1e-12);
        let xi_load = xi_branch(eps_mid, s_am, f_am - s_am).clamp(0.0, 1.0);
        let sig_load = s_am + (f_am - s_am) * xi_load;
        // Unloading starts from the peak martensite fraction at 5.5 % strain (partial transformation, xi_peak = 0.8214).
        let xi_peak = xi_branch(0.055, s_am, f_am - s_am).clamp(0.0, 1.0);
        let xi_unload = xi_branch(eps_mid, f_ma, s_ma - f_ma).clamp(0.0, 1.0);
        assert!(xi_unload < xi_peak, "unloading must be on the reverse transformation branch");
        let sig_unload = f_ma + (s_ma - f_ma) * xi_unload;
        assert!(
            (sig_load - 374.859e6).abs() < 2.0e3 && (sig_unload - 177.170e6).abs() < 2.0e3,
            "hand values {sig_load} / {sig_unload} vs 374.859 / 177.170 MPa"
        );
        assert!(
            (sig[55] - sig_load).abs() / sig_load < 1e-4,
            "loading plateau at 3.025 % strain {:.3} MPa vs closed form {:.3} MPa",
            sig[55] * 1e-6,
            sig_load * 1e-6
        );
        assert!(
            (sig[145] - sig_unload).abs() / sig_unload < 1e-4,
            "unloading plateau at 3.025 % strain {:.3} MPa vs closed form {:.3} MPa",
            sig[145] * 1e-6,
            sig_unload * 1e-6
        );
        // Dissipated energy: fine midpoint integral of the closed-form loop. The model integrates with the trapezoid rule
        // on 100 steps per half cycle (about 2e-4 relative below the fine value, computed by hand), so 2e-3 is a
        // discretisation bound, not a fit.
        let sig_rev = |e: f64| -> f64 {
            let k = (1.0 - xi_peak) / ea + xi_peak / em;
            let s_el = (e - eps_l * xi_peak) / k;
            let xi_r = xi_branch(e, f_ma, s_ma - f_ma);
            if s_el >= f_ma + (s_ma - f_ma) * xi_peak {
                s_el // elastic unloading of the partly transformed state
            } else if xi_r <= 0.0 {
                e * ea // reverse transformation complete: elastic austenite
            } else {
                f_ma + (s_ma - f_ma) * xi_r
            }
        };
        let sig_fwd = |e: f64| -> f64 {
            if e <= s_am / ea { e * ea } else { s_am + (f_am - s_am) * xi_branch(e, s_am, f_am - s_am).min(1.0) }
        };
        let n_int = 100_000;
        let h = 0.055 / n_int as f64;
        let w_exact: f64 = (0..n_int).map(|i| (sig_fwd((i as f64 + 0.5) * h) - sig_rev((i as f64 + 0.5) * h)) * h).sum();
        assert!((w_exact - 9.3481e6).abs() < 2.0e3, "hand W_diss {w_exact} vs 9.3481e6");
        assert!(
            (w_diss - w_exact).abs() / w_exact < 2e-3,
            "W_diss {:.4} MJ/m^3 vs closed-form loop area {:.4} MJ/m^3",
            w_diss * 1e-6,
            w_exact * 1e-6
        );

        // Self-expanding Nitinol stent radial forces: RRF (loading) > COF (unloading) > 0 (ordering only: the ring-strut
        // model has no closed-form force reference here)
        let stent = NitinolStent::default();
        let (rrf, cof) = stent.evaluate_crimp_and_deploy(0.0022, 40).expect("stent radial");
        let mid_rrf = rrf[20].total_radial_force_n;
        let mid_cof = cof[20].total_radial_force_n;
        assert!(mid_cof > 0.0, "COF must be positive");
        assert!(mid_rrf >= mid_cof, "hysteretic RRF {mid_rrf} must exceed or equal COF {mid_cof}");
    }

    #[test]
    fn womersley_poiseuille_limit_and_pulsatile_fsi_cycle() {
        let r = 0.003;
        let rho = 1060.0;
        let mu = 0.0035;
        let grad_p = Complex64::new(500.0, 0.0);

        // Very low Womersley number alpha -> 0 must match Hagen-Poiseuille
        let wom_low = womersley_harmonic(r, 1e-4, rho, mu, grad_p);
        assert!(wom_low.womersley_alpha < 0.02);
        assert!((wom_low.amplitude_ratio_to_poiseuille - 1.0).abs() < 1e-4);

        let q_poiseuille = std::f64::consts::PI * r.powi(4) / (8.0 * mu) * 500.0;
        assert!((wom_low.flow_phasor_m3_s.re - q_poiseuille).abs() / q_poiseuille < 1e-4);

        // Physiologic heart rate: alpha ~ 4-5 has inertia lag and reduced amplitude ratio
        let wom_hr = womersley_harmonic(r, 2.0 * std::f64::consts::PI * 1.167, rho, mu, grad_p);
        assert!(wom_hr.womersley_alpha > 2.0);
        assert!(wom_hr.amplitude_ratio_to_poiseuille < 0.9);

        let fsi = ArterialSegmentFsi::default();
        let cyc = fsi.simulate_cardiac_cycle(6, 64).expect("cardiac FSI");
        assert!(cyc.systolic_pressure_mmhg > cyc.diastolic_pressure_mmhg);
        assert!(cyc.pulsatile_radial_strain_pct > 0.0);
        assert!(cyc.time_averaged_wss_pa > 0.1);
    }
}
