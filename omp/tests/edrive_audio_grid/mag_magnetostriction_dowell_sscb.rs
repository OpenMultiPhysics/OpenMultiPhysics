//! Analytic checks for nonlinear magnetostriction transformer hum (strictly even 2f/4f/6f
//! harmonics & Rayleigh radiated SPL), Dowell (1966) proximity-effect AC resistance for solid vs
//! Litz wire, medium-frequency iGSE core loss, and SiC SSCB fault-interruption energy balance.

use omp::mag::magnetostriction::{
    LitzWindingSpec, MagnetostrictionCurve, SscbSpec, TransformerHumModel, compute_transformer_hum,
    dowell_ac_resistance_factor, litz_wire_ac_resistance, mf_transformer_core_loss,
    simulate_sscb_fault_interruption,
};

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

    // 3. Medium-frequency iGSE core loss helper (20 kHz, 800 V DAB transformer)
    let core_res = mf_transformer_core_loss(
        800.0,
        16,
        1.2e-3,
        4.5e-4,
        20_000.0,
        0.5,
        0.045, // MnZn/nanocrystalline class Steinmetz ks
        1.45,
        2.35,
    )
    .expect("MF iGSE core loss");
    assert!(core_res.b_peak_t > 0.2 && core_res.b_peak_t < 1.2);
    assert!(core_res.total_core_loss_w > 0.0 && core_res.igse_loss_density_w_m3 > 0.0);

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
    let expected_e_mov = 0.5 * sscb.l_line_h * expected_i_peak.powi(2) * sscb.v_clamp_v
        / (sscb.v_clamp_v - sscb.v_source_v);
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
