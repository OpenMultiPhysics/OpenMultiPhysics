//! Coupled inductors (`el_coupled_inductors`, dots at p1 and p2, currents counted into the dots) with
//! L1 = 10 mH, L2 = 40 mH, k = 0.8, so M = k·sqrt(L1·L2) = 16 mH, no winding resistance. Source: the inductance matrix
//! v1 = L1·di1/dt + M·di2/dt, v2 = M·di1/dt + L2·di2/dt (Hayt & Kemmerly, circuit analysis, mutual inductance).
//! * Open secondary (10 MΩ to ground, i2 ≈ 0): v2 = (M/L1)·v1 = 1.6·v1, with the sign of the dot convention.
//! * Open primary, source on the secondary: v1 = (M/L2)·v2 = 0.4·v2. The product of the two voltage ratios is
//!   M²/(L1·L2) = k² = 0.64, independent of the inductances.
//! * Shorted secondary, primary on v = V·sin(ωt) (V = 10 V, f = 1 kHz, zero initial state): the primary sees the leakage
//!   inductance L_sc = L1·(1 − k²) = 3.6 mH, i1 = V·(1 − cos ωt)/(ω·L_sc), the secondary current opposes it,
//!   i2 = −(M/L2)·i1 = −0.4·i1 (flux conservation L2·i2 + M·i1 = 0), and the stored energy ½·L1·i1² + M·i1·i2 + ½·L2·i2²
//!   equals ½·L_sc·i1².
//! Tolerances: 1e-3 of the amplitude. The scheme is second order (TR-BDF2) at 500 steps per period, so the amplitude
//! error is about (ω·dt)²/12 ≈ 1e-5 relative to the amplitude; the 10 MΩ load adds a ratio error of
//! ω·L2/10 MΩ ≈ 2.5e-5.

use crate::common::*;

const L1: f64 = 10e-3;
const L2: f64 = 40e-3;
const K: f64 = 0.8;
const F: f64 = 1e3;

fn sine_study(p: &mut Project) {
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 3.0 / F;
    p.study.dt = 1.0 / (500.0 * F);
    p.study.out_dt = p.study.dt;
}

/// Source "Vs" (sine, 10 V) on the winding `driven` (1 or 2) of "CL"; the other winding is open (10 MΩ to ground).
fn open_winding(driven: u8) -> Project {
    let mut m = B::new("coupled open", "");
    let g = m.add("el_ground", "GND", 0.0, 0.0, &[]);
    let vs = m.add("el_vsource", "Vs", 0.0, 0.0, &[("wave", ch("Sine")), ("amp", n(10.0)), ("freq", n(F))]);
    let cl = m.add("el_coupled_inductors", "CL", 0.0, 0.0, &[("l1", n(L1)), ("l2", n(L2)), ("k", n(K))]);
    let ro = m.add("el_resistor", "Ropen", 0.0, 0.0, &[("r", n(1e7))]);
    let (drv, opn) = if driven == 1 { ("p1", "p2") } else { ("p2", "p1") };
    let (drv_n, opn_n) = if driven == 1 { ("n1", "n2") } else { ("n2", "n1") };
    m.con(vs, "p", cl, drv);
    m.con(vs, "n", g, "p");
    m.con(cl, drv_n, g, "p");
    m.con(cl, opn, ro, "p");
    m.con(ro, "n", g, "p");
    m.con(cl, opn_n, g, "p");
    let mut p = m.p;
    sine_study(&mut p);
    p
}

#[test]
fn open_circuit_voltage_ratios_follow_the_mutual_inductance() {
    let mm = K * (L1 * L2).sqrt();
    let amp = 10.0;
    // winding 1 driven: v2 = (M/L1)·v1
    let r1 = run(&open_winding(1), 0);
    let (v1, v2) = (channel(&r1, "CL", "voltage"), channel(&r1, "CL", "voltage 2"));
    let ratio_12 = mm / L1;
    for q in 0..r1.time.len() {
        assert!(
            (v2[q] - ratio_12 * v1[q]).abs() < 1e-3 * ratio_12 * amp,
            "t = {}: v2 {} vs {}·v1 = {}",
            r1.time[q],
            v2[q],
            ratio_12,
            ratio_12 * v1[q]
        );
    }
    let peak2 = v2.iter().fold(0.0f64, |a, x| a.max(x.abs()));
    assert!(rel(peak2, ratio_12 * amp) < 1e-3, "secondary peak {peak2} V vs {} V", ratio_12 * amp);
    // winding 2 driven: v1 = (M/L2)·v2
    let r2 = run(&open_winding(2), 0);
    let (w1, w2) = (channel(&r2, "CL", "voltage"), channel(&r2, "CL", "voltage 2"));
    let ratio_21 = mm / L2;
    for q in 0..r2.time.len() {
        assert!(
            (w1[q] - ratio_21 * w2[q]).abs() < 1e-3 * ratio_21 * amp,
            "t = {}: v1 {} vs {}·v2 = {}",
            r2.time[q],
            w1[q],
            ratio_21,
            ratio_21 * w2[q]
        );
    }
    // reciprocity: the product of the ratios is k²
    assert!(rel(ratio_12 * ratio_21, K * K) < 1e-12);
    let peak1 = w1.iter().fold(0.0f64, |a, x| a.max(x.abs()));
    assert!(
        rel((peak2 / amp) * (peak1 / amp), K * K) < 2e-3,
        "measured ratio product {} vs k² = {}",
        (peak2 / amp) * (peak1 / amp),
        K * K
    );
}

#[test]
fn shorted_secondary_shows_the_leakage_inductance() {
    let mm = K * (L1 * L2).sqrt();
    let (amp, w) = (10.0, 2.0 * std::f64::consts::PI * F);
    let l_sc = L1 * (1.0 - K * K);
    let mut m = B::new("coupled short", "");
    let g = m.add("el_ground", "GND", 0.0, 0.0, &[]);
    let vs = m.add("el_vsource", "Vs", 0.0, 0.0, &[("wave", ch("Sine")), ("amp", n(amp)), ("freq", n(F))]);
    let cl = m.add("el_coupled_inductors", "CL", 0.0, 0.0, &[("l1", n(L1)), ("l2", n(L2)), ("k", n(K))]);
    m.con(vs, "p", cl, "p1");
    m.con(vs, "n", g, "p");
    m.con(cl, "n1", g, "p");
    m.con(cl, "p2", g, "p");
    m.con(cl, "n2", g, "p");
    let mut p = m.p;
    sine_study(&mut p);
    let r = run(&p, 0);
    let (i1, i2, e) = (channel(&r, "CL", "current"), channel(&r, "CL", "current 2"), channel(&r, "CL", "energy"));
    let i_pk = 2.0 * amp / (w * l_sc);
    assert!(i_pk > 0.8, "reference peak current {i_pk} A");
    for q in 0..r.time.len() {
        let t = r.time[q];
        let i1_ref = amp * (1.0 - (w * t).cos()) / (w * l_sc);
        assert!((i1[q] - i1_ref).abs() < 1e-3 * i_pk, "t = {t}: i1 {} vs {i1_ref}", i1[q]);
        assert!((i2[q] + (mm / L2) * i1[q]).abs() < 1e-3 * i_pk, "t = {t}: i2 {} vs {}", i2[q], -(mm / L2) * i1[q]);
        let e_ref = 0.5 * l_sc * i1_ref * i1_ref;
        assert!((e[q] - e_ref).abs() < 2e-3 * 0.5 * l_sc * i_pk * i_pk, "t = {t}: energy {} vs {e_ref}", e[q]);
    }
}
