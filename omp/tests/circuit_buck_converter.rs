//! Buck converter in continuous conduction: V_out = D·V_in minus the semiconductor drops, inductor ripple
//! ΔI = (V_in − V_out)·D/(L·f_sw), power balance with the device losses.

mod common;
use common::*;
use omp::circuit::calc;

/// Mean of a channel over the samples with t ≥ t0.
fn mean_after(r: &CaseResult, comp: &str, name: &str, t0: f64) -> f64 {
    let d = channel(r, comp, name);
    let v: Vec<f64> = r.time.iter().zip(&d).filter(|(t, _)| **t >= t0).map(|(_, y)| *y).collect();
    v.iter().sum::<f64>() / v.len() as f64
}

#[test]
fn buck_converter() {
    let p = demo_id("el_buck");
    let r = run(&p, 0);
    let t0 = 2e-4;
    let vout = mean_after(&r, "C1", "voltage", t0);
    // ideal 12 V minus the MOSFET / diode / inductor drops (a few hundred mV)
    assert!(vout > 11.4 && vout < 12.0, "Vout {vout}");
    // inductor ripple over one switching period (10 µs) at the end
    let il = channel(&r, "L1", "current");
    let tail: Vec<f64> = r.time.iter().zip(&il).filter(|(t, _)| **t >= 3.9e-4 - 1e-9).map(|(_, y)| *y).collect();
    let ripple = tail.iter().cloned().fold(f64::NEG_INFINITY, f64::max) - tail.iter().cloned().fold(f64::INFINITY, f64::min);
    let (_, di, _) = calc::buck(24.0, 12.0, 60e-6, 47e-6, 100e3);
    assert!(rel(ripple, di) < 0.35, "ripple {ripple} vs {di}");
    // power balance: input = output + losses of the devices and the inductor
    let pin = mean_after(&r, "Vin", "power delivered", t0);
    let pout = mean_after(&r, "Rload", "power", t0);
    assert!(pin > pout && pout / pin > 0.9, "efficiency {}", pout / pin);
    let loss_q = last(&r, "Q1", "total loss (average)");
    let loss_d = last(&r, "D1", "total loss (average)");
    assert!(loss_q > 0.1 && loss_d > 0.3, "losses {loss_q} {loss_d}");
    // the junction temperature rises above the ambient
    assert!(last(&r, "Q1", "junction temperature") > 25.0);
}
