//! Boost converter in continuous conduction: V_out = V_in/(1 − D) minus drops, mean inductor current I_out/(1 − D).

mod common;
use common::*;

fn mean_after(r: &CaseResult, comp: &str, name: &str, t0: f64) -> f64 {
    let d = channel(r, comp, name);
    let v: Vec<f64> = r.time.iter().zip(&d).filter(|(t, _)| **t >= t0).map(|(_, y)| *y).collect();
    v.iter().sum::<f64>() / v.len() as f64
}

#[test]
fn boost_converter() {
    let p = demo_id("el_boost");
    let r = run(&p, 0);
    let vout = mean_after(&r, "C1", "voltage", 2e-4);
    assert!(vout > 22.5 && vout < 24.2, "Vout {vout}");
    let il = mean_after(&r, "L1", "current", 2e-4);
    // I_L = I_out/(1 − D) = (Vout/10 Ω)/0.5
    assert!(rel(il, vout / 10.0 / 0.5) < 0.06, "I_L {il}");
    let ripple_v = {
        let d = channel(&r, "C1", "voltage");
        let tail: Vec<f64> = r.time.iter().zip(&d).filter(|(t, _)| **t >= 3.9e-4).map(|(_, y)| *y).collect();
        tail.iter().cloned().fold(f64::NEG_INFINITY, f64::max) - tail.iter().cloned().fold(f64::INFINITY, f64::min)
    };
    assert!(ripple_v > 0.05 && ripple_v < 0.3, "ripple {ripple_v}");
}
