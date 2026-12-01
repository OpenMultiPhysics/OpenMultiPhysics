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
    // power balance: input = output + losses of the devices and the inductor. The input power is pulsed at
    // the switching frequency and the output samples (5 per period, landing on the gate edges) alias it, so
    // the balance uses the energy integrated over every solver step by ammeters in the input and output lines
    let mut b = B::new("x", "");
    b.p = demo_id("el_buck");
    let (vin, q) = (b.p.components.iter().find(|c| c.name == "Vin").unwrap().id, b.p.components.iter().find(|c| c.name == "Q1").unwrap().id);
    b.p.connections.retain(|x| !((x.a.comp == vin && x.a.interface == "p" && x.b.comp == q) || (x.b.comp == vin && x.b.interface == "p" && x.a.comp == q)));
    let am = b.add("el_ammeter", "Iin", 0.0, 0.0, &[]);
    b.con(vin, "p", am, "p");
    b.con(am, "n", q, "d");
    let r2 = run(&b.p, 0);
    let window = |comp: &str| {
        let e = channel(&r2, comp, "energy");
        let k = r2.time.iter().position(|t| *t >= t0 - 1e-12).unwrap();
        (e.last().unwrap() - e[k]) / (r2.time.last().unwrap() - r2.time[k])
    };
    let (pin, pout) = (window("Iin"), window("Iout"));
    println!("input {pin} W, output {pout} W, efficiency {} (sampled input power {})", pout / pin, mean_after(&r, "Vin", "power delivered", t0));
    assert!(pin > pout && pout / pin > 0.9 && pout / pin < 0.99, "efficiency {}", pout / pin);
    let loss_q = last(&r, "Q1", "total loss (average)");
    let loss_d = last(&r, "D1", "total loss (average)");
    assert!(loss_q > 0.1 && loss_d > 0.3, "losses {loss_q} {loss_d}");
    // the junction temperature rises above the ambient
    assert!(last(&r, "Q1", "junction temperature") > 25.0);
}
