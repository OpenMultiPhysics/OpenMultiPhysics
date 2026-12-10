//! L0 closed-form transmission-line, ampacity/fusing, via parasitic, crosstalk, and return-path
//! validation against open textbook references:
//! - Hammerstad & Jensen (IEEE MTT-S 1980, Eq. 6–7, 17), Kirschning & Jansen (IEEE MTT 1982, 1984 Eq. 3–6),
//!   Wheeler (IEEE MTT 1978) / Cohn (IRE Trans. MTT 1955), Wadell (*Transmission Line Design Handbook*, 1991).
//! - Onderdonk copper fusing formula & open copper trace heating power-law fit.
//! - Goldfarb & Pucel (1991) / Johnson & Graham (1993) via inductance & quarter-wave stub notch.

use omp::pcb::board::BoardModel;
use omp::pcb::intent::{BoardType, DesignIntent};
use omp::pcb::l0::{
    C0, TraceAmpacityInput, coupled_line_crosstalk, decap_mounting_inductance_nh,
    diff_microstrip_kirschning_jansen, diff_stripline_cohn, evaluate_l0,
    microstrip_hammerstad_jansen, onderdonk_fusing_current, rectangular_loop_inductance_nh,
    stripline_wheeler, trace_ampacity, via_current_capacity, via_parasitics,
};

#[test]
fn l0_microstrip_stripline_and_differential_impedances_match_textbooks() {
    // 1. Static thin microstrip (Hammerstad & Jensen 1980): ε_r = 4.2, w/h = 1.85, t = 0
    //    => Z_0 = 52.098 Ω, ε_eff = 3.1861.
    let ms = microstrip_hammerstad_jansen(0.37, 0.20, 0.0, 4.2, 0.0);
    assert!(
        (ms.z0_ohm - 52.0979).abs() < 0.05,
        "microstrip Z0 = {:.4} Ω vs Hammerstad-Jensen 52.0979 Ω",
        ms.z0_ohm
    );
    assert!(
        (ms.eps_eff - 3.1861).abs() < 0.005,
        "microstrip ε_eff = {:.5} vs Hammerstad-Jensen 3.1861",
        ms.eps_eff
    );

    // 2. Quantitative Hammerstad–Jensen (1980, Eq. 9) finite-thickness static + Kirschning–Jansen (1982) ε_eff(f)
    //    & Hammerstad–Jensen (1980, Eq. 17) Z_0(f) dispersion on h = 1.0 mm, w = 1.85 mm, t = 0.035 mm, ε_r = 4.2
    //    at f = 15 GHz (f*h = 1.5 GHz·cm):
    //    static: ε_eff = 3.15207, Z_0 = 51.7255 Ω; 15 GHz: ε_eff = 3.16475, Z_0 = 51.9260 Ω.
    let ms_dc = microstrip_hammerstad_jansen(1.85, 1.0, 0.035, 4.2, 0.0);
    let ms_hf = microstrip_hammerstad_jansen(1.85, 1.0, 0.035, 4.2, 15.0e9);
    assert!(
        (ms_dc.eps_eff - 3.15207).abs() < 0.001 && (ms_dc.z0_ohm - 51.7255).abs() < 0.05,
        "static thick microstrip: ε_eff={:.5}, Z0={:.4} Ω",
        ms_dc.eps_eff,
        ms_dc.z0_ohm
    );
    assert!(
        (ms_hf.eps_eff - 3.16475).abs() < 0.001 && (ms_hf.z0_ohm - 51.9260).abs() < 0.05,
        "15 GHz dispersed microstrip: ε_eff={:.5} (exp 3.16475), Z0={:.4} Ω (exp 51.9260 Ω)",
        ms_hf.eps_eff,
        ms_hf.z0_ohm
    );
    assert!(ms_hf.eps_eff > ms_dc.eps_eff && ms_hf.z0_ohm > ms_dc.z0_ohm);

    // 3. Centered stripline (Wheeler 1978 / Wadell §3.3.1): b = 0.60 mm, w = 0.24 mm, t = 0.035 mm,
    //    ε_r = 4.2 => exact Wheeler Z_0 = 48.3533 Ω (agrees within 0.44% of Cohn thick stripline 48.1428 Ω).
    let sl = stripline_wheeler(0.24, 0.60, 0.035, 4.2);
    assert!(
        (sl.z0_ohm - 48.3533).abs() < 0.05,
        "stripline Z0 = {:.4} Ω vs exact Wheeler 48.3533 Ω",
        sl.z0_ohm
    );
    assert!((sl.eps_eff - 4.2).abs() < 1e-12);

    // Zero-thickness stripline check against exact conformal-mapping elliptic integral (55.10 Ω):
    let sl_t0 = stripline_wheeler(0.24, 0.60, 0.0, 4.2);
    assert!(
        (sl_t0.z0_ohm - 55.0718).abs() < 0.05,
        "zero-thickness stripline Z0 = {:.4} Ω vs Wheeler 55.0718 Ω (exact elliptic 55.10 Ω)",
        sl_t0.z0_ohm
    );

    // 4. Edge-coupled differential microstrip (Kirschning & Jansen 1984, Eq. 3–6 with e^{-g} in Q_4):
    //    Narrow pair (u = 0.5, g = 2.0, t = 0, ε_r = 4.2): Z_e = 103.840 Ω, Z_o = 90.859 Ω.
    let dp_narrow = diff_microstrip_kirschning_jansen(0.10, 0.40, 0.20, 0.0, 4.2, 0.0);
    assert!(
        (dp_narrow.z_even_ohm - 103.8400).abs() < 0.05
            && (dp_narrow.z_odd_ohm - 90.8586).abs() < 0.05,
        "KJ84 narrow (u=0.5, g=2.0): Z_e={:.4} (exp 103.840), Z_o={:.4} (exp 90.859)",
        dp_narrow.z_even_ohm,
        dp_narrow.z_odd_ohm
    );

    //    Wide pair (u = 1.4, g = 0.9, t = 0, ε_r = 4.2): Z_e = 69.545 Ω, Z_o = 51.728 Ω, Z_diff = 103.455 Ω.
    let dp_wide = diff_microstrip_kirschning_jansen(0.28, 0.18, 0.20, 0.0, 4.2, 0.0);
    assert!(
        (dp_wide.z_even_ohm - 69.5449).abs() < 0.05
            && (dp_wide.z_odd_ohm - 51.7277).abs() < 0.05
            && (dp_wide.z_diff_ohm - 103.4553).abs() < 0.10,
        "KJ84 wide (u=1.4, g=0.9): Z_e={:.4}, Z_o={:.4}, Z_diff={:.4}",
        dp_wide.z_even_ohm,
        dp_wide.z_odd_ohm,
        dp_wide.z_diff_ohm
    );

    //    Loose coupling (g = 15): both Z_even and Z_odd converge to single-line Z_0 = 61.031 Ω within 0.5%.
    let dp_loose = diff_microstrip_kirschning_jansen(0.28, 3.00, 0.20, 0.0, 4.2, 0.0);
    let single_28 = microstrip_hammerstad_jansen(0.28, 0.20, 0.0, 4.2, 0.0);
    assert!(
        (dp_loose.z_even_ohm - single_28.z0_ohm).abs() / single_28.z0_ohm < 0.005
            && (dp_loose.z_odd_ohm - single_28.z0_ohm).abs() / single_28.z0_ohm < 0.005,
        "loose coupling (g=15): Z_e={:.3}, Z_o={:.3} vs single Z_0={:.3}",
        dp_loose.z_even_ohm,
        dp_loose.z_odd_ohm,
        single_28.z0_ohm
    );

    // 5. Edge-coupled stripline (Cohn 1955): homogeneous dielectric => k_C == k_L => zero FEXT.
    let dp_sl = diff_stripline_cohn(0.20, 0.20, 0.60, 0.035, 4.2);
    assert!(dp_sl.z_even_ohm > dp_sl.z_odd_ohm);
    assert!(
        (dp_sl.k_c - dp_sl.k_l).abs() < 1e-12,
        "homogeneous stripline must have k_C == k_L: {} vs {}",
        dp_sl.k_c,
        dp_sl.k_l
    );
    let xt_sl = coupled_line_crosstalk(&dp_sl, 50.0, 0.2);
    assert!(xt_sl.fext_db <= -119.0, "stripline FEXT should vanish, got {:.1} dB", xt_sl.fext_db);
    assert!(xt_sl.next_db > -30.0, "tightly coupled stripline NEXT should be significant");
}

#[test]
fn l0_ampacity_onderdonk_via_stub_and_board_return_path_checks() {
    // 1. Open empirical trace ampacity: 1 mm wide, 1 oz (0.035 mm) external vs internal at ΔT = 10 K.
    let amp_ext = trace_ampacity(
        &TraceAmpacityInput {
            width_mm: 1.0,
            thickness_mm: 0.035,
            is_external: true,
            board_thickness_mm: 1.6,
            has_adjacent_plane: false,
            ambient_c: 25.0,
        },
        2.0,
        10.0,
        None,
    );
    let amp_int = trace_ampacity(
        &TraceAmpacityInput {
            width_mm: 1.0,
            thickness_mm: 0.035,
            is_external: false,
            board_thickness_mm: 1.6,
            has_adjacent_plane: false,
            ambient_c: 25.0,
        },
        2.0,
        10.0,
        None,
    );
    let expected_ext = 0.048 * 10.0_f64.powf(0.44) * (0.035 * 1_550.003_1_f64).powf(0.725);
    assert!(
        (amp_ext.ampacity_a - expected_ext).abs() < 1e-6,
        "external trace ampacity = {:.6} A vs exact fit {:.6} A",
        amp_ext.ampacity_a,
        expected_ext
    );
    assert!(
        (amp_ext.ampacity_a / amp_int.ampacity_a - 2.0).abs() < 1e-6,
        "external/internal ampacity ratio = {:.9} vs exact 2.0",
        amp_ext.ampacity_a / amp_int.ampacity_a
    );

    // 2. Exact Onderdonk fusing current for 1 mm x 0.035 mm trace over 10 ms pulse: 101.0518 A.
    let i_fuse = onderdonk_fusing_current(0.035, 25.0, 0.01);
    assert!(
        (i_fuse - 101.0518).abs() < 0.05,
        "Onderdonk 10 ms fusing current = {:.4} A vs exact 101.0518 A",
        i_fuse
    );

    // 3. Via current capacity & stub resonance exact formula f = c / (4 * L_stub * sqrt(eps_r)).
    let (v_area, v_r, v_i) = via_current_capacity(0.30, 0.025, 1.6, 10.0, 25.0);
    assert!(v_area > 0.02 && v_r > 1e-4 && v_i > 1.0);

    let stub_mm = 1.0;
    let er = 4.0;
    let vp = via_parasitics(1.6, 0.3, 0.6, 1.0, er, stub_mm);
    let f_exact_ghz = C0 / (4.0 * 1e-3 * er.sqrt()) * 1e-9; // 37.474057 GHz
    assert!(
        (vp.f_stub_ghz - f_exact_ghz).abs() < 1e-6,
        "via stub resonance {:.6} GHz vs exact {:.6} GHz",
        vp.f_stub_ghz,
        f_exact_ghz
    );
    assert!(vp.l_nh > 0.5 && vp.l_nh < 2.5, "1.6 mm through-via L = {:.3} nH", vp.l_nh);

    // 4. Hot-loop inductance & decap mounting inductance using air-line microstrip L_trace.
    let l_tight = rectangular_loop_inductance_nh(4.0, 2.0, 1.0, 0.035, Some(0.2));
    let l_wide = rectangular_loop_inductance_nh(16.0, 8.0, 1.0, 0.035, Some(0.2));
    assert!(l_wide > 3.0 * l_tight, "wider loop {l_wide:.2} nH must exceed tight {l_tight:.2} nH");

    // 0.35 mm trace over 0.20 mm plane has L_trace = 0.320 nH/mm; two 2.7 mm longer traces add 1.727 nH.
    let l_dec_short = decap_mounting_inductance_nh(0.3, 0.35, 0.2, 0.3, 1.0);
    let l_dec_long = decap_mounting_inductance_nh(3.0, 0.35, 0.2, 0.3, 1.0);
    let delta_l = l_dec_long - l_dec_short;
    assert!(
        (delta_l - 1.727).abs() < 0.02,
        "decap trace delta L = {delta_l:.3} nH vs expected 1.727 nH (short={l_dec_short:.3}, long={l_dec_long:.3})"
    );

    // 5. Return-path split detection on a board with an explicit cutout in the In1.Cu GND zone.
    let mut board = BoardModel::sample_4layer_mixed_signal();
    let intent = DesignIntent::from_board_defaults(&board, BoardType::MixedSignal);
    let rep_clean = evaluate_l0(&board, &intent, None);
    assert_eq!(rep_clean.plane_split_crossings, 0);

    board.zones[0]
        .cutouts_mm
        .push(vec![[52.0, 15.0], [58.0, 15.0], [58.0, 25.0], [52.0, 25.0]]);
    let rep_split = evaluate_l0(&board, &intent, None);
    assert!(
        rep_split.plane_split_crossings >= 2,
        "expected >= 2 plane-split crossings for USB_DP/DN, got {}",
        rep_split.plane_split_crossings
    );
}
