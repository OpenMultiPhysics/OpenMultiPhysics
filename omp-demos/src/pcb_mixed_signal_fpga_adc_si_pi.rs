#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};
use omp_core::pcb::l0::{
    C0, coupled_line_crosstalk, decap_mounting_inductance_nh, diff_microstrip_kirschning_jansen,
    via_current_capacity, via_parasitics,
};

/// Mixed-signal FPGA + ADC PDN target-impedance network (4-tier decap stack + power-via ESL) and
/// 2-section coupled-microstrip MTL aggressor-to-victim NEXT/FEXT crosstalk AC sweep (10 kHz - 200 MHz).
///
/// Analytic checks:
/// 1. FPGA PDN (`Z_PDN` probe): VRM (R = 15 mOhm, L = 120 nH) feeding a 4-tier ceramic decoupling
///    stack (22 uF bulk, 4.7 uF mid, 1 uF mid-HF, 100 nF HF) whose mounting ESLs are computed from
///    pad-to-via geometry via `omp_core::pcb::l0::decap_mounting_inductance_nh`, plus a shared FPGA BGA
///    power-via barrel (`L_PwrVia` from `via_parasitics`). DC impedance equals R_vrm = 15 mOhm;
///    staggered SRFs keep |Z_PDN| <= Z_target = 0.10 Ohm across 0.5-30 MHz before rising inductively.
/// 2. Coupled-line SI crosstalk (`V_VictimNEXT` & `V_VictimFEXT`): 60 mm parallel 50 Ohm microstrip
///    aggressor and ADC victim (w = 0.25 mm, s = 0.20 mm, h = 0.15 mm FR-4, eps_r = 4.2) discretized
///    into two cascaded mutually coupled MTL sections (`el_coupled_inductors` + mutual C_m + self C_g)
///    with launch and receiver via pi-models. Below saturation, NEXT and FEXT rise at +20 dB/decade
///    consistent with Paul (2008) weak-coupling coefficients k_C and k_L.
pub fn build() -> Project {
    // Physical PCB geometry -> L0 decap mounting ESL, BGA power via, and coupled microstrip RLGC
    let esl_bulk = decap_mounting_inductance_nh(1.2, 0.50, 0.60, 0.30, 1.6) * 1e-9;
    let esl_mid = decap_mounting_inductance_nh(0.8, 0.40, 0.35, 0.25, 1.2) * 1e-9;
    let esl_mid_hf = decap_mounting_inductance_nh(0.5, 0.35, 0.25, 0.20, 1.0) * 1e-9;
    let esl_hf = decap_mounting_inductance_nh(0.3, 0.30, 0.18, 0.20, 0.8) * 1e-9;

    // 4-via parallel BGA power delivery via group (1.2 mm stackup)
    let pwr_via = via_parasitics(1.2, 0.25, 0.55, 0.95, 4.2, 0.0);
    let (_, pwr_via_r, _) = via_current_capacity(0.25, 0.025, 1.2, 15.0, 25.0);
    let l_pwr_via = (pwr_via.l_nh / 4.0) * 1e-9;
    let r_pwr_via = pwr_via_r / 4.0;

    // Coupled parallel 50 Ohm microstrip traces (60 mm coupling length, 2 cascaded sections)
    let pair = diff_microstrip_kirschning_jansen(0.25, 0.20, 0.15, 0.035, 4.2, 100.0e6);
    let xtalk = coupled_line_crosstalk(&pair, 60.0, 0.5);
    let vp_e = C0 / pair.eps_eff_even.sqrt();
    let vp_o = C0 / pair.eps_eff_odd.sqrt();
    let l_self_per_m = 0.5 * (pair.z_even_ohm / vp_e + pair.z_odd_ohm / vp_o);
    let c_even_per_m = 1.0 / (pair.z_even_ohm * vp_e);
    let c_odd_per_m = 1.0 / (pair.z_odd_ohm * vp_o);
    let c_gnd_per_m = c_even_per_m;
    let c_mut_per_m = 0.5 * (c_odd_per_m - c_even_per_m).max(1.0e-12);

    let sec_len_m = 0.030; // 2 sections x 30 mm = 60 mm coupled span
    let l_sec = l_self_per_m * sec_len_m;
    let k_ind = pair.k_l.clamp(0.02, 0.90);
    let c_gnd_sec = c_gnd_per_m * sec_len_m;
    let c_mut_sec = c_mut_per_m * sec_len_m;

    // Signal layer-transition via pi-model (0.8 mm transition, 0.20 mm drill)
    let sig_via = via_parasitics(0.8, 0.20, 0.45, 0.85, 4.2, 0.35);
    let l_sig_via = sig_via.l_nh * 1e-9;
    let c_sig_via_half = 0.5 * sig_via.c_pf * 1e-12;

    let f_srf = |c: f64, l: f64| 1.0 / (2.0 * std::f64::consts::PI * (c * l).sqrt()) * 1e-6;

    let mut b = B::new(
        "PCB mixed-signal FPGA + ADC - PDN target impedance and SI crosstalk (AC sweep)",
        &format!(
            "Frequency-domain Power Integrity (PI) and Signal Integrity (SI) AC sweep from 10 kHz to 200 MHz \
on a mixed-signal FPGA + ADC board. Top lane models the 1.8 V FPGA PDN: VRM (15 mOhm, 120 nH) feeding \
four parallel ceramic decoupling tiers (22 uF, 4.7 uF, 1 uF, 100 nF) with geometry-derived mounting ESLs \
({:.2}, {:.2}, {:.2}, {:.2} nH -> SRFs {:.2}, {:.2}, {:.2}, {:.1} MHz) through a 4-via BGA power-via \
inductance ({:.2} nH) probed by el_zprobe (Z_PDN) against Z_target = 0.10 Ohm. Bottom lane models a \
60 mm edge-coupled FR-4 microstrip aggressor/victim pair (w = 0.25 mm, s = 0.20 mm, h = 0.15 mm: \
Z_even = {:.1} Ohm, Z_odd = {:.1} Ohm, k_L = {:.3}, k_C = {:.3}) discretized as two cascaded mutually \
coupled RLGC MTL sections with launch/receive signal via pi-models (L_via = {:.2} nH, C_via = {:.2} pF), \
probing both near-end (V_VictimNEXT) and far-end (V_VictimFEXT) ADC crosstalk. Analytic checks: \
DC |Z_PDN| = 15 mOhm; staggered SRFs suppress anti-resonance peaks below 0.10 Ohm across 0.5-30 MHz; \
Paul (2008) 0.5 ns edge estimates NEXT = {:.1} dB and FEXT = {:.1} dB.",
            esl_bulk * 1e9,
            esl_mid * 1e9,
            esl_mid_hf * 1e9,
            esl_hf * 1e9,
            f_srf(22e-6, esl_bulk),
            f_srf(4.7e-6, esl_mid),
            f_srf(1.0e-6, esl_mid_hf),
            f_srf(100e-9, esl_hf),
            l_pwr_via * 1e9,
            pair.z_even_ohm,
            pair.z_odd_ohm,
            k_ind,
            pair.k_c,
            sig_via.l_nh,
            sig_via.c_pf,
            xtalk.next_db,
            xtalk.fext_db,
        ),
    );

    // ------------------------------------------------------------------ Lane 1: 4-tier FPGA PDN + BGA power via
    let v_pdn_exc = b.add(
        "el_vsource",
        "PDN_AC_Ref",
        40.0,
        100.0,
        &[("wave", ch("Sine")), ("ac_mag", n(0.0)), ("ac_phase", n(0.0))],
    );
    let r_vrm = b.add("el_resistor", "R_VRM", 150.0, 60.0, &[("r", n(0.015))]);
    let l_vrm = b.add("el_inductor", "L_VRM", 260.0, 60.0, &[("l", n(120e-9)), ("r", n(0.0))]);

    // Decap 1: 22 uF bulk
    let r_c1 = b.add("el_resistor", "ESR_22uF", 380.0, 90.0, &[("r", n(0.012))]);
    let l_c1 = b.add("el_inductor", "ESL_22uF", 380.0, 160.0, &[("l", n(esl_bulk)), ("r", n(0.0))]);
    let c1 = b.add("el_capacitor", "C_Bulk_22uF", 380.0, 230.0, &[("c", n(22e-6))]);

    // Decap 2: 4.7 uF mid-low
    let r_c2 = b.add("el_resistor", "ESR_4u7", 510.0, 90.0, &[("r", n(0.014))]);
    let l_c2 = b.add("el_inductor", "ESL_4u7", 510.0, 160.0, &[("l", n(esl_mid)), ("r", n(0.0))]);
    let c2 = b.add("el_capacitor", "C_Mid_4u7", 510.0, 230.0, &[("c", n(4.7e-6))]);

    // Decap 3: 1 uF mid-HF
    let r_c3 = b.add("el_resistor", "ESR_1uF", 640.0, 90.0, &[("r", n(0.016))]);
    let l_c3 = b.add("el_inductor", "ESL_1uF", 640.0, 160.0, &[("l", n(esl_mid_hf)), ("r", n(0.0))]);
    let c3 = b.add("el_capacitor", "C_MidHF_1uF", 640.0, 230.0, &[("c", n(1.0e-6))]);

    // Decap 4: 100 nF HF
    let r_c4 = b.add("el_resistor", "ESR_100nF", 770.0, 90.0, &[("r", n(0.022))]);
    let l_c4 = b.add("el_inductor", "ESL_100nF", 770.0, 160.0, &[("l", n(esl_hf)), ("r", n(0.0))]);
    let c4 = b.add("el_capacitor", "C_HF_100nF", 770.0, 230.0, &[("c", n(100e-9))]);

    // Shared FPGA BGA power-via inductance -> target impedance probe
    let l_bga_via = b.add(
        "el_inductor",
        "L_PwrVia",
        910.0,
        60.0,
        &[("l", n(l_pwr_via)), ("r", n(r_pwr_via))],
    );
    let z_pdn = b.add("el_zprobe", "Z_PDN", 1040.0, 140.0, &[]);

    // ------------------------------------------------------------------ Lane 2: 2-section coupled MTL + via transitions -> NEXT/FEXT
    let v_agg = b.add(
        "el_vsource",
        "V_Aggressor",
        40.0,
        420.0,
        &[("wave", ch("Sine")), ("ac_mag", n(1.0)), ("ac_phase", n(0.0))],
    );
    let r_agg_s = b.add("el_resistor", "R_AggSrc", 160.0, 420.0, &[("r", n(50.0))]);
    let c_v1a = b.add("el_capacitor", "ViaLaunch_C1", 250.0, 360.0, &[("c", n(c_sig_via_half))]);
    let l_v1 = b.add("el_inductor", "ViaLaunch_L", 310.0, 420.0, &[("l", n(l_sig_via)), ("r", n(0.02))]);
    let c_v1b = b.add("el_capacitor", "ViaLaunch_C2", 370.0, 360.0, &[("c", n(c_sig_via_half))]);

    let mtl1 = b.add(
        "el_coupled_inductors",
        "MTL_Sec1",
        470.0,
        470.0,
        &[("l1", n(l_sec)), ("l2", n(l_sec)), ("k", n(k_ind)), ("r1", n(0.18)), ("r2", n(0.18))],
    );
    let c_m1 = b.add("el_capacitor", "C_Mut1", 590.0, 470.0, &[("c", n(c_mut_sec))]);
    let c_g1a = b.add("el_capacitor", "C_Agg1", 590.0, 380.0, &[("c", n(c_gnd_sec))]);
    let c_g1v = b.add("el_capacitor", "C_Vic1", 590.0, 570.0, &[("c", n(c_gnd_sec))]);

    let mtl2 = b.add(
        "el_coupled_inductors",
        "MTL_Sec2",
        720.0,
        470.0,
        &[("l1", n(l_sec)), ("l2", n(l_sec)), ("k", n(k_ind)), ("r1", n(0.18)), ("r2", n(0.18))],
    );
    let c_m2 = b.add("el_capacitor", "C_Mut2", 840.0, 470.0, &[("c", n(c_mut_sec))]);
    let c_g2a = b.add("el_capacitor", "C_Agg2", 840.0, 380.0, &[("c", n(c_gnd_sec))]);
    let c_g2v = b.add("el_capacitor", "C_Vic2", 840.0, 570.0, &[("c", n(c_gnd_sec))]);

    let l_v2 = b.add("el_inductor", "ViaRx_L", 950.0, 530.0, &[("l", n(l_sig_via)), ("r", n(0.02))]);
    let r_agg_l = b.add("el_resistor", "R_AggLoad", 980.0, 420.0, &[("r", n(50.0))]);
    let r_vic_n = b.add("el_resistor", "R_VicNear", 310.0, 560.0, &[("r", n(50.0))]);
    let r_vic_f = b.add("el_resistor", "R_VicFar", 1070.0, 530.0, &[("r", n(50.0))]);
    let v_next = b.add("el_voltmeter", "V_VictimNEXT", 180.0, 560.0, &[]);
    let v_fext = b.add("el_voltmeter", "V_VictimFEXT", 1180.0, 530.0, &[]);

    let gnd = b.add("el_ground", "GND", 590.0, 690.0, &[]);

    // Wire PDN bus
    b.con(v_pdn_exc, "p", r_vrm, "p");
    b.con(v_pdn_exc, "n", gnd, "p");
    b.con(r_vrm, "n", l_vrm, "p");
    for (r_c, l_c, c_d) in [(r_c1, l_c1, c1), (r_c2, l_c2, c2), (r_c3, l_c3, c3), (r_c4, l_c4, c4)] {
        b.con(l_vrm, "n", r_c, "p");
        b.con(r_c, "n", l_c, "p");
        b.con(l_c, "n", c_d, "p");
        b.con(c_d, "n", gnd, "p");
    }
    b.con(l_vrm, "n", l_bga_via, "p");
    b.con(l_bga_via, "n", z_pdn, "p");
    b.con(z_pdn, "n", gnd, "p");

    // Wire coupled aggressor / victim 2-section MTL + via transitions
    b.con(v_agg, "p", r_agg_s, "p");
    b.con(v_agg, "n", gnd, "p");
    b.con(r_agg_s, "n", c_v1a, "p");
    b.con(c_v1a, "n", gnd, "p");
    b.con(r_agg_s, "n", l_v1, "p");
    b.con(l_v1, "n", c_v1b, "p");
    b.con(c_v1b, "n", gnd, "p");
    b.con(l_v1, "n", mtl1, "p1");

    b.con(mtl1, "n1", c_g1a, "p");
    b.con(c_g1a, "n", gnd, "p");
    b.con(mtl1, "n1", c_m1, "p");
    b.con(c_m1, "n", mtl1, "n2");
    b.con(mtl1, "n2", c_g1v, "p");
    b.con(c_g1v, "n", gnd, "p");

    b.con(mtl1, "n1", mtl2, "p1");
    b.con(mtl1, "n2", mtl2, "p2");

    b.con(mtl2, "n1", c_g2a, "p");
    b.con(c_g2a, "n", gnd, "p");
    b.con(mtl2, "n1", c_m2, "p");
    b.con(c_m2, "n", mtl2, "n2");
    b.con(mtl2, "n2", c_g2v, "p");
    b.con(c_g2v, "n", gnd, "p");

    b.con(mtl2, "n1", r_agg_l, "p");
    b.con(r_agg_l, "n", gnd, "p");

    b.con(r_vic_n, "p", mtl1, "p2");
    b.con(r_vic_n, "n", gnd, "p");
    b.con(v_next, "p", mtl1, "p2");
    b.con(v_next, "n", gnd, "p");

    b.con(mtl2, "n2", l_v2, "p");
    b.con(l_v2, "n", r_vic_f, "p");
    b.con(r_vic_f, "n", gnd, "p");
    b.con(v_fext, "p", r_vic_f, "p");
    b.con(v_fext, "n", gnd, "p");

    b.note(80.0, 10.0, "Top: 4-Tier FPGA PDN + BGA Power Via Z(f) | Bottom: 2-Stage Coupled MTL + Launch/Rx Vias (NEXT & FEXT)");

    let s = &mut b.p.study;
    s.kind = StudyKind::Frequency;
    s.f_min = 10.0e3;
    s.f_max = 200.0e6;
    s.n_freq = 200;
    s.freq_log = true;
    s.gravity = [0.0; 3];
    b.p
}
