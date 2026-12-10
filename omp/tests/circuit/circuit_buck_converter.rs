//! Buck converter in continuous conduction (24 V -> 12 V ideal, D = 0.5, f_sw = 100 kHz,
//! L = 60 µH with R_L = 5 mΩ, C = 47 µF, R_load = 2.4 Ω, MOSFET R_on = 15 mΩ, Schottky
//! V_f = 0.35 V, R_d = 12 mΩ; Erickson & Maksimović, Fundamentals of Power Electronics, Ch. 2–3):
//!   - Conduction-loss-adjusted steady output:
//!     V_out = (D V_in - (1 - D) V_f) / (1 + R_eff / R_load) = 11.7345 V (< 0.5%).
//!   - Mean inductor current I_L = V_out / R_load = 4.8894 A (< 0.5%).
//!   - Switching ripples after LC envelope settles (t_end = 1.2 ms ≈ 5.3 τ_LC with τ_LC = 2 R C =
//!     225.6 µs, dt = out_dt = 0.25 µs giving 40 pts per 10 µs switching period and hitting exact
//!     peak/valley times at 0, 2.5, 5, 7.5, 10 µs):
//!       ΔI_L = (V_in - V_out_ref - I_L_ref (R_on + R_L)) D / (L f_sw) = 1.0140 A (< 1%)
//!       ΔV_out = ΔI_L / (8 C f_sw) = 0.02697 V (< 2%, accounting for ~0.9% RC load-damping shift).
//!   - Power balance with the device losses.

use crate::common::*;

/// Mean of a channel over the samples with t ≥ t0.
fn mean_after(r: &CaseResult, comp: &str, name: &str, t0: f64) -> f64 {
    let d = channel(r, comp, name);
    let v: Vec<f64> = r.time.iter().zip(&d).filter(|(t, _)| **t >= t0 - 1e-12).map(|(_, y)| *y).collect();
    v.iter().sum::<f64>() / v.len() as f64
}

fn peak_to_peak_after(r: &CaseResult, comp: &str, name: &str, t0: f64) -> f64 {
    let d = channel(r, comp, name);
    let tail: Vec<f64> = r.time.iter().zip(&d).filter(|(t, _)| **t >= t0 - 1e-12).map(|(_, y)| *y).collect();
    tail.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
        - tail.iter().cloned().fold(f64::INFINITY, f64::min)
}

#[test]
fn buck_converter() {
    let mut p = demo_id("el_buck");
    // Refine sampling to 0.25 µs (40 pts / 10 µs period) and run to 1.2 ms (5.3 τ_LC, τ_LC = 2 R C = 225.6 µs)
    // so the 3 kHz LC start-up transient decays below 0.5% of the switching ripple.
    p.study.t_end = 1.2e-3;
    p.study.dt = 0.25e-6;
    p.study.out_dt = 0.25e-6;
    let r = run(&p, 0);

    let (vin, duty, fsw, l, c, r_load) = (24.0, 0.5, 100e3, 60e-6, 47e-6, 2.4);
    let (r_l, r_on, v_f, r_d) = (5e-3, 0.015, 0.35, 0.012);
    let r_eff = r_l + duty * r_on + (1.0 - duty) * r_d;
    let vout_ref = (duty * vin - (1.0 - duty) * v_f) / (1.0 + r_eff / r_load);
    let il_ref = vout_ref / r_load;

    let t0 = 9e-4;
    let vout = mean_after(&r, "C1", "voltage", t0);
    assert!(
        rel(vout, vout_ref) < 0.005,
        "Vout {vout:.4} V vs conduction-loss-adjusted {vout_ref:.4} V"
    );
    let il_mean = mean_after(&r, "L1", "current", t0);
    assert!(
        rel(il_mean, il_ref) < 0.005,
        "I_L mean {il_mean:.4} A vs Vout_ref/R={il_ref:.4} A"
    );

    // Independent analytical inductor current and output voltage ripples over the final switching period (10 µs)
    let t_rip = p.study.t_end - 1.0 / fsw;
    let ripple_i = peak_to_peak_after(&r, "L1", "current", t_rip);
    let di_ref = (vin - vout_ref - il_ref * (r_on + r_l)) * duty / (l * fsw);
    assert!(
        rel(ripple_i, di_ref) < 0.01,
        "I_L ripple {ripple_i:.5} A vs independent {di_ref:.5} A"
    );
    let ripple_v = peak_to_peak_after(&r, "C1", "voltage", t_rip);
    let dv_ref = di_ref / (8.0 * c * fsw);
    assert!(
        rel(ripple_v, dv_ref) < 0.02,
        "Vout ripple {ripple_v:.5} V vs ΔI/(8*C*f_sw)={dv_ref:.5} V"
    );

    // power balance: input = output + losses of the devices and the inductor. The input power is pulsed at
    // the switching frequency, so the balance uses the energy integrated over every solver step by ammeters
    // in the input and output lines.
    let mut b = B::new("x", "");
    b.p = demo_id("el_buck");
    let (vin_id, q) = (b.p.components.iter().find(|c| c.name == "Vin").unwrap().id, b.p.components.iter().find(|c| c.name == "Q1").unwrap().id);
    b.p.connections.retain(|x| !((x.a.comp == vin_id && x.a.interface == "p" && x.b.comp == q) || (x.b.comp == vin_id && x.b.interface == "p" && x.a.comp == q)));
    let am = b.add("el_ammeter", "Iin", 0.0, 0.0, &[]);
    b.con(vin_id, "p", am, "p");
    b.con(am, "n", q, "d");
    let r2 = run(&b.p, 0);
    let t0_bal = 2e-4;
    let window = |comp: &str| {
        let e = channel(&r2, comp, "energy");
        let k = r2.time.iter().position(|t| *t >= t0_bal - 1e-12).unwrap();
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
