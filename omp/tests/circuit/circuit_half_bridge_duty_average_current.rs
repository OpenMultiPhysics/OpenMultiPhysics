//! Half bridge (`el_half_bridge`) with duty D = 0.3 from V_dc = 100 V into an inductor with series resistance
//! (L = 10 mH, R = 10 Ω, so L/R = 1 ms) to ground. Source: volt-second balance of an inductor, Erickson & Maksimovic,
//! Fundamentals of Power Electronics, ch. 2 (principle of inductor volt-second balance).
//! * Averaged model: the leg output is the ideal D·V_dc = 30 V, so i(t) = (D·V_dc/R)·(1 − exp(−t·R/L)) exactly; tolerance
//!   1e-3 of the 3 A final value (the circuit solver is second order at 50 points per switching period of the automatic
//!   step).
//! * Switching model with ideal switches (R_on = 1 mΩ, 10 kHz, triangle carrier, no dead time): in periodic steady state
//!   the mean inductor voltage is zero, so the mean current is D·V_dc/(R + R_on) = 2.9997 A whatever the ripple (the
//!   ripple is D·(1 − D)·V_dc/(L·f_sw) = 0.21 A peak to peak). Averaged over the last 10 ms (10 time constants after the
//!   start) with 20 samples per switching period, tolerance 2e-3 relative: the start-up residual is e^−10 = 5e-5, the
//!   trapezoid rule on the kinked ripple adds < 1e-4, the on-resistance is in the reference.

use crate::common::*;

const VDC: f64 = 100.0;
const D: f64 = 0.3;
const R: f64 = 10.0;
const L: f64 = 10e-3;
const FSW: f64 = 10e3;

fn half_bridge(averaged: bool) -> CaseResult {
    let mut m = B::new("half bridge", "");
    let g = m.add("el_ground", "GND", 0.0, 0.0, &[]);
    let v = m.add("el_vsource", "Vdc", 0.0, 0.0, &[("dc", n(VDC))]);
    let model = if averaged { "Averaged (ideal duty)" } else { "Switching (PWM, power devices)" };
    let hb = m.add(
        "el_half_bridge",
        "Leg",
        0.0,
        0.0,
        &[
            ("model", ch(model)),
            ("device", ch("Ideal switch")),
            ("r_on", n(1e-3)),
            ("fsw", n(FSW)),
            ("duty", f(FnSpec::Const { v: D })),
        ],
    );
    let l = m.add("el_inductor", "L1", 0.0, 0.0, &[("l", n(L)), ("r", n(R))]);
    m.con(v, "p", hb, "dcp");
    m.con(v, "n", g, "p");
    m.con(hb, "dcn", g, "p");
    m.con(hb, "out", l, "p");
    m.con(l, "n", g, "p");
    let mut p = m.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 0.02;
    p.study.dt = 1.0 / (20.0 * FSW);
    p.study.out_dt = p.study.dt;
    run(&p, 0)
}

#[test]
fn averaged_half_bridge_charges_the_inductor_exponentially() {
    let r = half_bridge(true);
    let i = channel(&r, "L1", "current");
    let i_end = D * VDC / R;
    let tau = L / R;
    for (t, im) in r.time.iter().zip(&i) {
        let exact = i_end * (1.0 - (-t / tau).exp());
        assert!((im - exact).abs() < 1e-3 * i_end, "t = {t}: {im} A vs {exact} A");
    }
    let vo = last(&r, "Leg", "leg output voltage");
    assert!(rel(vo, D * VDC) < 1e-6, "leg output voltage {vo} V vs {} V", D * VDC);
}

#[test]
fn switching_half_bridge_mean_current_follows_volt_second_balance() {
    let r = half_bridge(false);
    let i = channel(&r, "L1", "current");
    let (t0, t1) = (0.01, r.time[r.time.len() - 1]);
    // trapezoid mean over [t0, t1]
    let (mut acc, mut span) = (0.0, 0.0);
    for q in 1..r.time.len() {
        if r.time[q - 1] >= t0 - 1e-12 {
            let h = r.time[q] - r.time[q - 1];
            acc += 0.5 * (i[q] + i[q - 1]) * h;
            span += h;
        }
    }
    let mean = acc / span;
    let exact = D * VDC / (R + 1e-3);
    assert!(span > 0.99 * (t1 - t0), "averaging window {span} s");
    assert!(rel(mean, exact) < 2e-3, "mean current {mean} A vs D·V_dc/(R + R_on) = {exact} A");
    // the ripple is the triangular one: ΔI = D(1 − D)V_dc/(L·f_sw). The samples (20 per period) may miss an extreme by one
    // sample of the slope (V_dc·(1 − D)/L·dt = 0.035 A), so the lower bound is 20 % below the reference.
    let tail: Vec<f64> = r.time.iter().zip(&i).filter(|(t, _)| **t >= t0).map(|(_, y)| *y).collect();
    let pp =
        tail.iter().cloned().fold(f64::NEG_INFINITY, f64::max) - tail.iter().cloned().fold(f64::INFINITY, f64::min);
    let pp_ref = D * (1.0 - D) * VDC / (L * FSW);
    assert!(pp > 0.8 * pp_ref && pp < 1.05 * pp_ref, "ripple {pp} A vs {pp_ref} A");
}
