//! Analytic checks for nonlinear magnetostriction transformer hum (strictly even 2f/4f/6f
//! harmonics & Rayleigh radiated SPL), Dowell (1966) proximity-effect AC resistance for solid vs
//! Litz wire, medium-frequency iGSE core loss, and SiC SSCB fault-interruption energy balance.
//!
//! References and closed forms asserted:
//! * Hum: strain `lambda(B) = lambda_s tanh^2(B/B_s) - lambda_dip (B/B_s)^2 exp(-(B/B_s)^2)` (Bozorth;
//!   Sablik & Jiles), harmonic amplitudes `2 |c_h|` of the Fourier series of `lambda(B_pk sin(theta))`
//!   (re-evaluated here on 4096 samples), tank amplification `1/sqrt((1-r^2)^2 + (2 zeta r)^2)`, and baffled
//!   circular piston (Rayleigh) power `W = 0.5 rho c S R1(2 k a) v^2` with `R1(x) = 1 - 2 J1(x)/x`, `J1` from
//!   its power series (Rayleigh, *Theory of Sound*, Vol. 2, baffled piston). Reference harmonic powers for the
//!   default model at 60 Hz, 2f / 4f / 6f harmonics: `B_pk = 0.9 T` -> `7.270e-6, 1.454e-6, 1.32e-10 W`
//!   (total `8.724e-6 W`); `B_pk = 1.65 T` -> `3.892e-5, 5.979e-5, 3.75e-8 W` (total `9.875e-5 W`).
//! * Dowell (1966) `F_R = D [ (sinh 2D + sin 2D)/(cosh 2D - cos 2D)
//!   + (2/3)(m^2-1)(sinh D - sin D)/(cosh D + cos D) ]` with `D = (h/delta) sqrt(eta)`, `h = (sqrt(pi)/2) d_s`,
//!   `delta = sqrt(rho/(pi mu_0 f))`, `m = layers sqrt(strands)`.
//!   At 20 kHz, `rho = 2.1e-8 Ohm m`: solid 2 mm wire `delta = 0.5157 mm`, `D = 3.1686`, `m = 3`, `F_R = 21.605`;
//!   Litz 400 x 0.1 mm `D = 0.14377`, `m = 60`, `F_R = 1.1709`.
//! * Square-wave core: `B_pk = V / (4 N f A_e)` and, from the iGSE of Venkatachalam et al. (PESC 2002) for a
//!   symmetric triangular flux (`|dB/dt| = 4 B_pk f`, swing `2 B_pk`) with
//!   `k_i = k_s / ((2 pi)^(alpha-1) * 2^(beta-alpha) * int_0^{2 pi} |cos|^alpha d theta)`:
//!   `p = k_i (2 B_pk)^(beta-alpha) (4 B_pk f)^alpha`. For 800 V, 16 turns, 1.2e-3 m^2, 20 kHz, `k_s = 0.045`,
//!   `alpha = 1.45`, `beta = 2.35`: `B_pk = 0.52083 T`, `p = 15451 W/m^3`.
//! * SSCB: closed-form peak current, MOV energy and clearing time for `R = 0`.

use omp::mag::magnetostriction::{
    LitzWindingSpec, MagnetostrictionCurve, SscbSpec, TransformerHumModel, compute_transformer_hum,
    dowell_ac_resistance_factor, litz_wire_ac_resistance, mf_transformer_core_loss, simulate_sscb_fault_interruption,
};
use std::f64::consts::PI;

/// Spectral reference for one hum case: `(h, strain_peak, sound_power_w)` per even harmonic, evaluated from the
/// documented formulas (see the file header) with finer sampling than the library uses.
fn hum_reference(m: &TransformerHumModel, f_hz: f64, b_pk: f64, max_h: u32) -> Vec<(u32, f64, f64)> {
    let lam = |b: f64| {
        let u = b / m.curve.b_sat_t;
        m.curve.lambda_sat * u.tanh().powi(2) - m.curve.lambda_dip * u * u * (-u * u).exp()
    };
    // Bessel J1 by its power series (adequate for the arguments 2ka = 5..16 used here).
    let j1 = |x: f64| {
        let (mut term, mut sum) = (0.5 * x, 0.5 * x);
        for k in 1..80 {
            term *= -(0.25 * x * x) / (k as f64 * (k as f64 + 1.0));
            sum += term;
        }
        sum
    };
    let n = 4096usize;
    let a_eq = (m.radiating_area_m2 / PI).sqrt();
    let (f_res, zeta) = m.tank_resonance.expect("default hum model has a tank resonance");
    let mut out = Vec::new();
    let mut h = 2u32;
    while h <= max_h {
        let (mut c, mut s) = (0.0, 0.0);
        for i in 0..n {
            let th = 2.0 * PI * (i as f64 + 0.5) / n as f64;
            let lv = lam(b_pk * th.sin());
            c += lv * (h as f64 * th).cos();
            s += lv * (h as f64 * th).sin();
        }
        let strain_peak = 2.0 / n as f64 * c.hypot(s);
        let f_h = h as f64 * f_hz;
        let r = f_h / f_res;
        let dyn_amp = 1.0 / ((1.0 - r * r).powi(2) + (2.0 * zeta * r).powi(2)).sqrt();
        let v = 2.0 * PI * f_h * 0.5 * m.core_limb_length_m * strain_peak * m.tank_transmissibility * dyn_amp;
        let x = 2.0 * (2.0 * PI * f_h / m.c_air) * a_eq;
        let r1 = 1.0 - 2.0 * j1(x) / x;
        out.push((h, strain_peak, 0.5 * m.rho_air * m.c_air * m.radiating_area_m2 * r1 * v * v));
        h += 2;
    }
    out
}

/// Mean over one cycle of `|cos theta|^alpha` by the midpoint rule (the integrand is C^1, error ~ n^-2.45).
fn mean_abs_cos_pow(alpha: f64) -> f64 {
    let n = 400_000usize;
    (0..n).map(|i| (2.0 * PI * (i as f64 + 0.5) / n as f64).cos().abs().powf(alpha)).sum::<f64>() / n as f64
}

#[test]
fn magnetostriction_hum_dowell_litz_igse_and_sscb_fault() {
    // 1. Even-symmetry magnetostriction -> 2f, 4f, 6f hum harmonics & saturation harmonic growth
    let curve = MagnetostrictionCurve::non_oriented_silicon_steel();
    assert!((curve.strain(1.2) - curve.strain(-1.2)).abs() < 1e-15);
    assert!(curve.strain(1.6) > curve.strain(0.8));

    let hum_model = TransformerHumModel::default();
    let hum_lo = compute_transformer_hum(&hum_model, 60.0, 0.9, 6).expect("hum at 0.9 T");
    let hum_hi = compute_transformer_hum(&hum_model, 60.0, 1.65, 6).expect("hum at 1.65 T");

    assert_eq!(hum_hi.harmonics.len(), 3);
    assert_eq!(hum_hi.harmonics[0].harmonic_order, 2);
    assert!((hum_hi.harmonics[0].freq_hz - 120.0).abs() < 1e-9);
    assert_eq!(hum_hi.harmonics[1].harmonic_order, 4);
    assert!((hum_hi.harmonics[1].freq_hz - 240.0).abs() < 1e-9);
    assert_eq!(hum_hi.harmonics[2].harmonic_order, 6);
    assert!((hum_hi.harmonics[2].freq_hz - 360.0).abs() < 1e-9);

    assert!(
        hum_hi.total_sound_power_w > hum_lo.total_sound_power_w && hum_hi.overall_spl_dba > hum_lo.overall_spl_dba,
        "higher flux density must radiate louder transformer hum: {:.1} vs {:.1} dB(A)",
        hum_hi.overall_spl_dba,
        hum_lo.overall_spl_dba
    );
    // Independent evaluation of the harmonic strain amplitudes and Rayleigh radiated powers. The library
    // samples one cycle at 256 points; the strain is analytic with its nearest complex singularity at
    // |Im theta| >= 1.1, so the aliasing error is below 1e-100 and a 1e-6 relative bound covers rounding only.
    for (hum, b_pk) in [(&hum_lo, 0.9), (&hum_hi, 1.65)] {
        let reference = hum_reference(&hum_model, 60.0, b_pk, 6);
        assert_eq!(hum.harmonics.len(), reference.len());
        for (hv, &(order, strain_ref, w_ref)) in hum.harmonics.iter().zip(&reference) {
            assert_eq!(hv.harmonic_order, order);
            assert!(
                (hv.strain_peak - strain_ref).abs() <= 1e-6 * strain_ref,
                "B = {b_pk} T harmonic {order}: strain {:.6e} vs {strain_ref:.6e}",
                hv.strain_peak
            );
            assert!(
                (hv.sound_power_w - w_ref).abs() <= 1e-6 * w_ref,
                "B = {b_pk} T harmonic {order}: radiated power {:.6e} W vs {w_ref:.6e} W",
                hv.sound_power_w
            );
        }
        let w_tot: f64 = reference.iter().map(|r| r.2).sum();
        assert!(
            (hum.total_sound_power_w - w_tot).abs() <= 1e-6 * w_tot,
            "B = {b_pk} T total power {:.6e} W vs {w_tot:.6e} W",
            hum.total_sound_power_w
        );
        // Sound power level re 1 pW, and the unweighted far-field level of a half-space source at r = 1 m:
        // p_rms^2 = rho c W / (2 pi r^2), summed over harmonics, referred to 20 uPa.
        let lw_ref = 10.0 * (w_tot / 1e-12).log10();
        assert!((hum.sound_power_level_db - lw_ref).abs() < 1e-5, "L_W {} dB vs {lw_ref} dB", hum.sound_power_level_db);
        let p_sq = hum_model.rho_air * hum_model.c_air * w_tot / (2.0 * PI * hum_model.mic_distance_m.powi(2));
        let spl_ref = 10.0 * (p_sq / (20e-6_f64).powi(2)).log10();
        assert!((hum.overall_spl_db - spl_ref).abs() < 1e-5, "SPL {} dB vs {spl_ref} dB", hum.overall_spl_db);
    }
    let ratio_4_to_2_lo = hum_lo.harmonics[1].strain_peak / hum_lo.harmonics[0].strain_peak.max(1e-18);
    let ratio_4_to_2_hi = hum_hi.harmonics[1].strain_peak / hum_hi.harmonics[0].strain_peak.max(1e-18);
    assert!(
        ratio_4_to_2_hi > ratio_4_to_2_lo,
        "nonlinear saturation must boost 4f/2f harmonic ratio: {:.3} vs {:.3}",
        ratio_4_to_2_hi,
        ratio_4_to_2_lo
    );

    // 2. Dowell (1966) proximity factor exact DC, low-Delta, and high-Delta limits
    assert!((dowell_ac_resistance_factor(0.0, 4.0) - 1.0).abs() < 1e-12);
    let d_small = 0.05;
    let m = 4.0;
    let fr_exact = dowell_ac_resistance_factor(d_small, m);
    let fr_asymp = 1.0 + ((5.0 * m * m - 1.0) / 45.0) * d_small.powi(4);
    assert!(
        (fr_exact - fr_asymp).abs() / fr_asymp < 1e-5,
        "Dowell small-Delta mismatch: exact {fr_exact} vs asymp {fr_asymp}"
    );
    let d_large = 12.0;
    let fr_hi = dowell_ac_resistance_factor(d_large, m);
    let fr_hi_asymp = d_large * (2.0 * m * m + 1.0) / 3.0;
    assert!(
        (fr_hi - fr_hi_asymp).abs() / fr_hi_asymp < 1e-4,
        "Dowell large-Delta mismatch: exact {fr_hi} vs asymp {fr_hi_asymp}"
    );

    // Compare 20 kHz solid round wire (d = 2.0 mm, 1 strand) vs equal-copper-area Litz wire (400 strands of 0.1 mm)
    let solid = LitzWindingSpec {
        strand_diameter_m: 2.0e-3,
        strands_per_turn: 1,
        winding_layers: 3,
        porosity: 0.85,
        resistivity_ohm_m: 2.1e-8,
        r_dc_ohm: 0.02,
    };
    let litz = LitzWindingSpec {
        strand_diameter_m: 0.10e-3,
        strands_per_turn: 400,
        winding_layers: 3,
        porosity: 0.70,
        resistivity_ohm_m: 2.1e-8,
        r_dc_ohm: 0.02,
    };
    let r_solid = litz_wire_ac_resistance(&solid, 20_000.0);
    let r_litz = litz_wire_ac_resistance(&litz, 20_000.0);
    assert!(
        r_litz.r_ac_ohm < 0.25 * r_solid.r_ac_ohm,
        "fine Litz wire AC resistance ({:.4} ohm) must be much lower than solid wire ({:.4} ohm) at 20 kHz",
        r_litz.r_ac_ohm,
        r_solid.r_ac_ohm
    );
    // Dowell factors worked out in the file header (delta = 0.51572 mm at 20 kHz, rho = 2.1e-8 Ohm m).
    for (res, d_ref, m_ref, fr_ref, label) in
        [(&r_solid, 3.168616, 3.0, 21.605017, "solid"), (&r_litz, 0.143774, 60.0, 1.170901, "Litz")]
    {
        assert!((res.skin_depth_m - 5.157210e-4).abs() < 1e-9, "{label} skin depth {} m", res.skin_depth_m);
        assert!((res.delta - d_ref).abs() < 1e-5 * d_ref, "{label} Dowell Delta {} vs {d_ref}", res.delta);
        assert!((res.m_eff - m_ref).abs() < 1e-12, "{label} m_eff {} vs {m_ref}", res.m_eff);
        assert!((res.f_r - fr_ref).abs() < 1e-5 * fr_ref, "{label} F_R {} vs {fr_ref}", res.f_r);
        assert!((res.r_ac_ohm - 0.02 * fr_ref).abs() < 1e-5 * 0.02 * fr_ref, "{label} R_ac {} ohm", res.r_ac_ohm);
    }

    // 3. Medium-frequency iGSE core loss helper (20 kHz, 800 V DAB transformer)
    let core_res = mf_transformer_core_loss(
        800.0, 16, 1.2e-3, 4.5e-4, 20_000.0, 0.5, 0.045, // MnZn/nanocrystalline class Steinmetz ks
        1.45, 2.35,
    )
    .expect("MF iGSE core loss");
    assert!(core_res.b_peak_t > 0.2 && core_res.b_peak_t < 1.2);
    assert!(core_res.total_core_loss_w > 0.0 && core_res.igse_loss_density_w_m3 > 0.0);
    // Square-wave flux: B_pk = V / (4 N f A_e). The 200-sample waveform is exactly triangular (two linear
    // ramps of 100 samples), so the iGSE sum equals the closed form to rounding; 1e-6 is a safe bound.
    let (v, n_turns, a_e, v_core, f_sw) = (800.0_f64, 16.0_f64, 1.2e-3_f64, 4.5e-4_f64, 20_000.0_f64);
    let (ks, alpha, beta) = (0.045_f64, 1.45_f64, 2.35_f64);
    let b_pk = v / (4.0 * n_turns * a_e * f_sw);
    assert!((core_res.b_peak_t - b_pk).abs() < 1e-9, "B_pk {} T vs V/(4 N f A) = {b_pk} T", core_res.b_peak_t);
    let k_i = ks / ((2.0 * PI).powf(alpha - 1.0) * 2.0 * PI * mean_abs_cos_pow(alpha) * 2.0_f64.powf(beta - alpha));
    let p_igse = k_i * (2.0 * b_pk).powf(beta - alpha) * (4.0 * b_pk * f_sw).powf(alpha);
    assert!(
        (core_res.igse_loss_density_w_m3 - p_igse).abs() < 1e-6 * p_igse,
        "iGSE loss density {} W/m^3 vs closed form {p_igse} W/m^3",
        core_res.igse_loss_density_w_m3
    );
    assert!(
        (core_res.total_core_loss_w - p_igse * v_core).abs() < 1e-6 * p_igse * v_core,
        "iGSE core loss {} W vs {} W",
        core_res.total_core_loss_w,
        p_igse * v_core
    );
    // Classic Steinmetz at the same (f, B_pk): p = k_s f^alpha B^beta.
    let p_steinmetz = ks * f_sw.powf(alpha) * b_pk.powf(beta);
    assert!(
        (core_res.steinmetz_sine_density_w_m3 - p_steinmetz).abs() < 1e-9 * p_steinmetz,
        "Steinmetz density {} W/m^3 vs {p_steinmetz} W/m^3",
        core_res.steinmetz_sine_density_w_m3
    );

    // 4. SSCB fault interruption transient & exact zero-resistance MOV energy balance
    // For R = 0: E_mov = 0.5 * L * I_peak^2 * V_clamp / (V_clamp - V_src)
    let sscb = SscbSpec {
        v_source_v: 800.0,
        l_line_h: 25.0e-6,
        r_line_ohm: 0.0,
        i_initial_a: 100.0,
        i_trip_a: 400.0,
        t_detect_s: 2.0e-6,
        v_clamp_v: 1300.0,
    };
    let fault = simulate_sscb_fault_interruption(&sscb).expect("SSCB fault sim");
    // Analytical closed-form targets computed strictly from input parameters (R = 0):
    //   I_peak  = I_trip + (V_src / L) * t_det = 464.0 A
    //   E_mov   = 0.5 * L * I_peak^2 * V_clamp / (V_clamp - V_src) = 6.99712 J
    //   t_clear = L*(I_trip - I_0)/V_src + t_det + L*I_peak/(V_clamp - V_src) = 34.575 us
    let expected_i_peak = sscb.i_trip_a + (sscb.v_source_v / sscb.l_line_h) * sscb.t_detect_s;
    let expected_e_mov =
        0.5 * sscb.l_line_h * expected_i_peak.powi(2) * sscb.v_clamp_v / (sscb.v_clamp_v - sscb.v_source_v);
    let expected_t_clear = sscb.l_line_h * (sscb.i_trip_a - sscb.i_initial_a) / sscb.v_source_v
        + sscb.t_detect_s
        + sscb.l_line_h * expected_i_peak / (sscb.v_clamp_v - sscb.v_source_v);
    assert!(
        (fault.i_peak_a - expected_i_peak).abs() / expected_i_peak < 1e-3,
        "SSCB I_peak: got {:.4} A, expected {:.4} A",
        fault.i_peak_a,
        expected_i_peak
    );
    assert!(
        (fault.mov_energy_j - expected_e_mov).abs() / expected_e_mov < 1e-3,
        "SSCB MOV energy: got {:.6} J, expected {:.6} J",
        fault.mov_energy_j,
        expected_e_mov
    );
    assert!(
        (fault.t_clear_s - expected_t_clear).abs() / expected_t_clear < 1e-3,
        "SSCB t_clear: got {:.6e} s, expected {:.6e} s",
        fault.t_clear_s,
        expected_t_clear
    );
}
