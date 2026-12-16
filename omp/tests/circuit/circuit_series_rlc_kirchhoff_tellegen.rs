//! Series RLC (R = 5 Ω, L = 2 mH, C = 20 µF) on v = 10 V·sin(2π·500 Hz·t), started from zero state: the element channels
//! obey Kirchhoff's laws and Tellegen's theorem at every output sample, and the energy balance closes.
//! * KCL (series loop): i_V = i_R = i_L = i_C; KVL: v_V = v_R + v_L + v_C.
//! * Tellegen: the power delivered by the source equals R·i² + v_L·i_L + v_C·i_C at every instant (sum of all branch
//!   powers with the passive sign convention = 0).
//! * Energy: ∫P_V dt = ∫P_R dt + ½·L·i_L² + ½·C·v_C² (the channels 'energy' of L and C), at the end of the run.
//! Reference for scale: the steady-state phasor current is V/|R + j(ωL − 1/(ωC))| = 10/10.85 = 0.92 A.
//! Tolerances: 1e-5 of the 0.92 A (1e-5 of 10 V) for the algebraic laws — the nodal equations enforce them, the margin is
//! the solver tolerance (reltol 1e-6) and the companion-model currents; 2e-3 on the energy balance (trapezoid integral of
//! the sampled power at 500 steps per period, second-order scheme: (ω·dt)²/12 ≈ 1e-5 plus the one-sample end effect).

use crate::common::*;

#[test]
fn series_rlc_obeys_kirchhoff_and_tellegen() {
    let (rr, l, c, amp, f0) = (5.0, 2e-3, 2e-5, 10.0, 500.0);
    let mut m = B::new("series rlc", "");
    let g = m.add("el_ground", "GND", 0.0, 0.0, &[]);
    let v1 = m.add("el_vsource", "V1", 0.0, 0.0, &[("wave", ch("Sine")), ("amp", n(amp)), ("freq", n(f0))]);
    let r1 = m.add("el_resistor", "R1", 100.0, 0.0, &[("r", n(rr))]);
    let l1 = m.add("el_inductor", "L1", 200.0, 0.0, &[("l", n(l))]);
    let c1 = m.add("el_capacitor", "C1", 300.0, 0.0, &[("c", n(c))]);
    m.con(v1, "p", r1, "p");
    m.con(r1, "n", l1, "p");
    m.con(l1, "n", c1, "p");
    m.con(c1, "n", g, "p");
    m.con(v1, "n", g, "p");
    let mut p = m.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 4e-3;
    p.study.dt = 1.0 / (500.0 * f0);
    p.study.out_dt = p.study.dt;
    let r = run(&p, 0);

    let w = 2.0 * std::f64::consts::PI * f0;
    let z = ((rr).powi(2) + (w * l - 1.0 / (w * c)).powi(2)).sqrt();
    let i_scale = amp / z;
    assert!(i_scale > 0.5 && i_scale < 1.5, "reference current {i_scale} A");
    let ch_ = |comp: &str, name: &str| channel(&r, comp, name);
    let (iv, ir, il, ic) = (ch_("V1", "current"), ch_("R1", "current"), ch_("L1", "current"), ch_("C1", "current"));
    let (vv, vr, vl, vc) = (ch_("V1", "voltage"), ch_("R1", "voltage"), ch_("L1", "voltage"), ch_("C1", "voltage"));
    let pv = ch_("V1", "power delivered");
    for q in 0..r.time.len() {
        let t = r.time[q];
        for (name, i) in [("R", ir[q]), ("L", il[q]), ("C", ic[q])] {
            assert!((iv[q] - i).abs() < 1e-5 * i_scale, "t = {t}: KCL, i_V = {} A vs i_{name} = {i} A", iv[q]);
        }
        assert!(
            (vv[q] - (vr[q] + vl[q] + vc[q])).abs() < 1e-5 * amp,
            "t = {t}: KVL, {} V vs {} V",
            vv[q],
            vr[q] + vl[q] + vc[q]
        );
        let p_sum = vr[q] * ir[q] + vl[q] * il[q] + vc[q] * ic[q];
        assert!(
            (pv[q] - p_sum).abs() < 1e-4 * amp * i_scale,
            "t = {t}: Tellegen, source {} W vs elements {p_sum} W",
            pv[q]
        );
    }
    // energy balance
    let trap =
        |y: &[f64]| r.time.windows(2).zip(y.windows(2)).map(|(t, y)| 0.5 * (y[0] + y[1]) * (t[1] - t[0])).sum::<f64>();
    let e_src = trap(&pv);
    let e_r = trap(&ch_("R1", "power"));
    let e_l = last(&r, "L1", "energy");
    let e_c = last(&r, "C1", "energy");
    let scale = e_r + e_l + e_c;
    assert!(scale > 1e-3, "energy scale {scale} J");
    assert!((e_src - scale).abs() < 2e-3 * scale, "source {e_src} J vs R {e_r} + L {e_l} + C {e_c} = {scale} J");
}
