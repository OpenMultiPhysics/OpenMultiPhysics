#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, FnSpec, Project, StudyKind, Value};
use omp_core::pcb::l0::{C0, diff_microstrip_kirschning_jansen, via_parasitics};

/// High-speed 90 Ohm USB differential pair (`D+` / `D-`) with launch/receiver via transitions
/// crossing a continuous reference plane versus a 6 mm reference-plane split (2 cases).
///
/// Analytic checks:
/// 1. Coupled differential microstrip (`w = 0.22 mm`, `s = 0.16 mm`, `h = 0.15 mm` FR-4, `eps_r = 4.2`)
///    evaluated via Kirschning-Jansen (1984) (`omp_core::pcb::l0::diff_microstrip_kirschning_jansen`)
///    gives Z_diff = 2 * Z_odd ~ 90 Ohm, modal coupling k_L and k_C, and propagation delay t_pd ~ 480 ps
///    over an 80 mm trace (4 mutually coupled RLGC sections of 20 mm each + launch/receive via pi-models).
/// 2. Case 1 ("Continuous reference plane"): matched return path (`l_split = 0.2 nH`, symmetric on D+/D-).
///    Complementary +/-0.8 V, 250 ps steps through 45 Ohm source terminations deliver a clean ~0.80 V
///    differential step to the matched 45 + 45 Ohm receiver (`V_FarRx_Diff`) with flat near-end TDR
///    (`V_NearTDR_Diff`) and near-zero intra-pair skew.
/// 3. Case 2 ("6 mm plane-split gap"): crossing an angled 6 mm slot inserts asymmetric return-path
///    inductances (`18 nH` on D+, `14 nH` on D-), creating a strong positive near-end TDR reflection
///    spike, slowed/ringing far-end differential step, and measurable intra-pair skew between `V_FarRx_P`
///    and `V_FarRx_N`.
pub fn build() -> Project {
    // 90 Ohm differential microstrip geometry -> Kirschning-Jansen modal RLGC (80 mm, 4 coupled sections)
    let pair = diff_microstrip_kirschning_jansen(0.22, 0.16, 0.15, 0.035, 4.2, 1.0e9);
    let vp_e = C0 / pair.eps_eff_even.sqrt();
    let vp_o = C0 / pair.eps_eff_odd.sqrt();
    let l_self_per_m = 0.5 * (pair.z_even_ohm / vp_e + pair.z_odd_ohm / vp_o);
    let c_even_per_m = 1.0 / (pair.z_even_ohm * vp_e);
    let c_odd_per_m = 1.0 / (pair.z_odd_ohm * vp_o);
    let c_gnd_per_m = c_even_per_m;
    let c_mut_per_m = 0.5 * (c_odd_per_m - c_even_per_m).max(1.0e-12);

    let sec_len_m = 0.020; // 4 x 20 mm = 80 mm total coupled differential pair
    let l_sec = l_self_per_m * sec_len_m;
    let k_ind = pair.k_l.clamp(0.05, 0.85);
    let c_gnd_sec = c_gnd_per_m * sec_len_m;
    let c_mut_sec = c_mut_per_m * sec_len_m;
    let t_pd_ps = (0.080 / vp_o) * 1e12;

    // Launch and receiver differential via transitions (0.6 mm shallow layer transition, backdrilled)
    let via = via_parasitics(0.6, 0.20, 0.45, 0.85, 4.2, 0.0);
    let l_via = via.l_nh * 1e-9;
    let c_via = via.c_pf * 1e-12;

    let mut b = B::new(
        "PCB USB differential pair - continuous plane versus reference-plane split (cases)",
        &format!(
            "Full differential-pair (D+/D-) return-path integrity comparison (2 cases). Models an 80 mm \
edge-coupled FR-4 differential microstrip (w = 0.22 mm, s = 0.16 mm, h = 0.15 mm, eps_r = 4.2: \
Kirschning-Jansen Z_diff = {:.1} Ohm, Z_odd = {:.1} Ohm, Z_even = {:.1} Ohm, k_L = {:.3}, odd-mode \
t_pd = {:.0} ps) discretized into four cascaded mutually coupled RLGC sections with launch and receiver \
via pi-models (L_via = {:.2} nH, C_via = {:.2} pF). Complementary +/-0.8 V, 250 ps rise-time drivers \
feed 45 Ohm source and load terminations. Mid-span parametric return-path inductances [l_split] and \
[l_split_n] compare a continuous reference plane (0.2 nH / 0.2 nH) against an angled 6 mm reference-plane \
slot (18 nH on D+ / 14 nH on D-). Analytic checks: Case 1 delivers a clean ~0.80 V matched differential \
step at V_FarRx_Diff with flat V_NearTDR_Diff; Case 2 exhibits a large positive inductive TDR reflection \
spike, edge degradation, and intra-pair skew between V_FarRx_P and V_FarRx_N.",
            pair.z_diff_ohm,
            pair.z_odd_ohm,
            pair.z_even_ohm,
            k_ind,
            t_pd_ps,
            via.l_nh,
            via.c_pf,
        ),
    );

    // Complementary differential Tx drivers + 45 Ohm source terminations
    let v_tx_p = b.add(
        "el_vsource",
        "V_USB_TxP",
        40.0,
        100.0,
        &[
            ("wave", ch("Pulse")),
            ("v1", n(0.0)),
            ("v2", n(0.8)),
            ("delay", n(0.5e-9)),
            ("rise", n(0.25e-9)),
            ("fall", n(0.25e-9)),
            ("width", n(10.0e-9)),
            ("period", n(20.0e-9)),
        ],
    );
    let v_tx_n = b.add(
        "el_vsource",
        "V_USB_TxN",
        40.0,
        340.0,
        &[
            ("wave", ch("Pulse")),
            ("v1", n(0.0)),
            ("v2", n(-0.8)),
            ("delay", n(0.5e-9)),
            ("rise", n(0.25e-9)),
            ("fall", n(0.25e-9)),
            ("width", n(10.0e-9)),
            ("period", n(20.0e-9)),
        ],
    );
    let r_src_p = b.add("el_resistor", "R_SrcP_45", 160.0, 100.0, &[("r", n(45.0))]);
    let r_src_n = b.add("el_resistor", "R_SrcN_45", 160.0, 340.0, &[("r", n(45.0))]);
    let v_near_diff = b.add("el_voltmeter", "V_NearTDR_Diff", 240.0, 220.0, &[]);

    // Launch via transitions (D+ and D-)
    let l_v_in_p = b.add("el_inductor", "ViaLaunchP", 290.0, 100.0, &[("l", n(l_via)), ("r", n(0.02))]);
    let c_v_in_p = b.add("el_capacitor", "C_ViaInP", 350.0, 40.0, &[("c", n(c_via))]);
    let l_v_in_n = b.add("el_inductor", "ViaLaunchN", 290.0, 340.0, &[("l", n(l_via)), ("r", n(0.02))]);
    let c_v_in_n = b.add("el_capacitor", "C_ViaInN", 350.0, 410.0, &[("c", n(c_via))]);

    // First half of coupled differential pair: Seg1 & Seg2
    let seg1 = b.add(
        "el_coupled_inductors",
        "DiffMTL_Seg1",
        430.0,
        220.0,
        &[("l1", n(l_sec)), ("l2", n(l_sec)), ("k", n(k_ind)), ("r1", n(0.12)), ("r2", n(0.12))],
    );
    let c_g1p = b.add("el_capacitor", "C_Gnd1P", 520.0, 80.0, &[("c", n(c_gnd_sec))]);
    let c_m1 = b.add("el_capacitor", "C_Diff1", 520.0, 220.0, &[("c", n(c_mut_sec))]);
    let c_g1n = b.add("el_capacitor", "C_Gnd1N", 520.0, 360.0, &[("c", n(c_gnd_sec))]);

    let seg2 = b.add(
        "el_coupled_inductors",
        "DiffMTL_Seg2",
        620.0,
        220.0,
        &[("l1", n(l_sec)), ("l2", n(l_sec)), ("k", n(k_ind)), ("r1", n(0.12)), ("r2", n(0.12))],
    );
    let c_g2p = b.add("el_capacitor", "C_Gnd2P", 710.0, 80.0, &[("c", n(c_gnd_sec))]);
    let c_m2 = b.add("el_capacitor", "C_Diff2", 710.0, 220.0, &[("c", n(c_mut_sec))]);
    let c_g2n = b.add("el_capacitor", "C_Gnd2N", 710.0, 360.0, &[("c", n(c_gnd_sec))]);

    // Mid-span reference-plane split discontinuity (angled crossing -> asymmetric D+/D- slot L)
    let l_split_p = b.add(
        "el_inductor",
        "L_PlaneSplitP",
        810.0,
        120.0,
        &[("l", Value::Param("l_split".into())), ("r", n(0.05))],
    );
    let l_split_n = b.add(
        "el_inductor",
        "L_PlaneSplitN",
        810.0,
        320.0,
        &[("l", Value::Param("l_split_n".into())), ("r", n(0.05))],
    );

    // Second half of coupled differential pair: Seg3 & Seg4
    let seg3 = b.add(
        "el_coupled_inductors",
        "DiffMTL_Seg3",
        930.0,
        220.0,
        &[("l1", n(l_sec)), ("l2", n(l_sec)), ("k", n(k_ind)), ("r1", n(0.12)), ("r2", n(0.12))],
    );
    let c_g3p = b.add("el_capacitor", "C_Gnd3P", 1020.0, 80.0, &[("c", n(c_gnd_sec))]);
    let c_m3 = b.add("el_capacitor", "C_Diff3", 1020.0, 220.0, &[("c", n(c_mut_sec))]);
    let c_g3n = b.add("el_capacitor", "C_Gnd3N", 1020.0, 360.0, &[("c", n(c_gnd_sec))]);

    let seg4 = b.add(
        "el_coupled_inductors",
        "DiffMTL_Seg4",
        1120.0,
        220.0,
        &[("l1", n(l_sec)), ("l2", n(l_sec)), ("k", n(k_ind)), ("r1", n(0.12)), ("r2", n(0.12))],
    );
    let c_g4p = b.add("el_capacitor", "C_Gnd4P", 1210.0, 80.0, &[("c", n(c_gnd_sec))]);
    let c_m4 = b.add("el_capacitor", "C_Diff4", 1210.0, 220.0, &[("c", n(c_mut_sec))]);
    let c_g4n = b.add("el_capacitor", "C_Gnd4N", 1210.0, 360.0, &[("c", n(c_gnd_sec))]);

    // Receiver via transitions + matched 45 + 45 Ohm termination + differential/single-ended probes
    let l_v_rx_p = b.add("el_inductor", "ViaRxP", 1310.0, 120.0, &[("l", n(l_via)), ("r", n(0.02))]);
    let l_v_rx_n = b.add("el_inductor", "ViaRxN", 1310.0, 320.0, &[("l", n(l_via)), ("r", n(0.02))]);
    let r_rx_p = b.add("el_resistor", "R_RxP_45", 1420.0, 120.0, &[("r", n(45.0))]);
    let r_rx_n = b.add("el_resistor", "R_RxN_45", 1420.0, 320.0, &[("r", n(45.0))]);
    let v_far_diff = b.add("el_voltmeter", "V_FarRx_Diff", 1540.0, 220.0, &[]);
    let v_far_p = b.add("el_voltmeter", "V_FarRx_P", 1540.0, 100.0, &[]);
    let v_far_n = b.add("el_voltmeter", "V_FarRx_N", 1540.0, 340.0, &[]);

    let gnd = b.add("el_ground", "GND", 810.0, 480.0, &[]);

    // Wire Tx + launch vias + near-end differential TDR probe
    b.con(v_tx_p, "p", r_src_p, "p");
    b.con(v_tx_p, "n", gnd, "p");
    b.con(v_tx_n, "p", r_src_n, "p");
    b.con(v_tx_n, "n", gnd, "p");

    b.con(r_src_p, "n", l_v_in_p, "p");
    b.con(r_src_n, "n", l_v_in_n, "p");
    b.con(r_src_p, "n", v_near_diff, "p");
    b.con(r_src_n, "n", v_near_diff, "n");

    b.con(l_v_in_p, "n", c_v_in_p, "p");
    b.con(c_v_in_p, "n", gnd, "p");
    b.con(l_v_in_n, "n", c_v_in_n, "p");
    b.con(c_v_in_n, "n", gnd, "p");

    // Wire Seg1 -> Seg2 -> PlaneSplit -> Seg3 -> Seg4
    b.con(l_v_in_p, "n", seg1, "p1");
    b.con(l_v_in_n, "n", seg1, "p2");
    b.con(seg1, "n1", c_g1p, "p");
    b.con(c_g1p, "n", gnd, "p");
    b.con(seg1, "n1", c_m1, "p");
    b.con(c_m1, "n", seg1, "n2");
    b.con(seg1, "n2", c_g1n, "p");
    b.con(c_g1n, "n", gnd, "p");

    b.con(seg1, "n1", seg2, "p1");
    b.con(seg1, "n2", seg2, "p2");
    b.con(seg2, "n1", c_g2p, "p");
    b.con(c_g2p, "n", gnd, "p");
    b.con(seg2, "n1", c_m2, "p");
    b.con(c_m2, "n", seg2, "n2");
    b.con(seg2, "n2", c_g2n, "p");
    b.con(c_g2n, "n", gnd, "p");

    b.con(seg2, "n1", l_split_p, "p");
    b.con(seg2, "n2", l_split_n, "p");
    b.con(l_split_p, "n", seg3, "p1");
    b.con(l_split_n, "n", seg3, "p2");

    b.con(seg3, "n1", c_g3p, "p");
    b.con(c_g3p, "n", gnd, "p");
    b.con(seg3, "n1", c_m3, "p");
    b.con(c_m3, "n", seg3, "n2");
    b.con(seg3, "n2", c_g3n, "p");
    b.con(c_g3n, "n", gnd, "p");

    b.con(seg3, "n1", seg4, "p1");
    b.con(seg3, "n2", seg4, "p2");
    b.con(seg4, "n1", c_g4p, "p");
    b.con(c_g4p, "n", gnd, "p");
    b.con(seg4, "n1", c_m4, "p");
    b.con(c_m4, "n", seg4, "n2");
    b.con(seg4, "n2", c_g4n, "p");
    b.con(c_g4n, "n", gnd, "p");

    // Wire Rx vias + matched 45 + 45 Ohm termination + far-end probes
    b.con(seg4, "n1", l_v_rx_p, "p");
    b.con(seg4, "n2", l_v_rx_n, "p");
    b.con(l_v_rx_p, "n", r_rx_p, "p");
    b.con(r_rx_p, "n", gnd, "p");
    b.con(l_v_rx_n, "n", r_rx_n, "p");
    b.con(r_rx_n, "n", gnd, "p");

    b.con(r_rx_p, "p", v_far_diff, "p");
    b.con(r_rx_n, "p", v_far_diff, "n");
    b.con(r_rx_p, "p", v_far_p, "p");
    b.con(v_far_p, "n", gnd, "p");
    b.con(r_rx_n, "p", v_far_n, "p");
    b.con(v_far_n, "n", gnd, "p");

    b.p.cases.cases = vec![
        Case { name: "Continuous reference plane".into(), active: true },
        Case { name: "6 mm plane-split gap".into(), active: true },
    ];
    b.p.cases.params = vec![
        CaseParam {
            name: "l_split".into(),
            unit: "H".into(),
            description: "D+ return-path slot inductance across reference-plane split".into(),
            values: vec![0.2e-9, 18.0e-9],
        },
        CaseParam {
            name: "l_split_n".into(),
            unit: "H".into(),
            description: "D- return-path slot inductance (asymmetric angled crossing skew)".into(),
            values: vec![0.2e-9, 14.0e-9],
        },
    ];

    b.note(260.0, 10.0, "90 Ohm Differential Pair (D+/D-): Launch Vias -> Coupled MTL -> Plane Split -> Rx Vias (TDR & Skew)");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 4.0e-9;
    s.dt = 20.0e-12;
    s.out_dt = 20.0e-12;
    s.gravity = [0.0; 3];
    b.p
}
