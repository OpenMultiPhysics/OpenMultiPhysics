//! IGBT, freewheel diode and inductor winding heating one shared heat sink (example `el_igbt_inductor_heatsink_chopper`).
//!
//! Physics: the heat interfaces of the IGBT (Foster junction network to the case node), the diode (loss goes straight
//! into the node) and the inductor winding (copper loss i^2 R(T)) feed the thermal mass `HeatSink` (C = 1 J/K),
//! which is connected to a fixed 298.15 K ambient through 0.2 K/W. Energy conservation of the node over the run:
//!   C * (T_end - T_0) + integral of the heat flow through Rsa  =  sum of the device losses * t_end,
//! with the devices' average losses reported as metrics (IGBT conduction + switching, diode conduction + switching,
//! winding "average heat dissipation"). The tolerance of 0.5 % covers the one-step stagger of the heat exchange and the
//! averaging of the metrics over the switching events.
//! The winding resistance obeys R(T) = R_0 (1 + alpha (T - T_ref)) with R_0 = 0.2 ohm, alpha = 0.0039 /K, T_ref = 25 C at
//! the reported winding temperature (relative tolerance 1e-4: the temperature changes by less than 1e-3 K per step).
//! The load current cannot exceed the loss-free chopper value 0.5 * 400 V / (10 + 0.2) ohm = 19.61 A and, with the
//! device drops, stays above 18 A once the 0.5 ms inductor time constant has passed many times in 20 ms.
//! The IGBT junction is warmer than the sink it feeds.

use crate::common::*;

#[test]
fn igbt_inductor_heatsink_energy() {
    let p = demo_id("el_igbt_inductor_heatsink_chopper");
    let r = run(&p, 0);
    let t_end = *r.time.last().unwrap();
    let c_sink = 1.0;
    let t_sink = last(&r, "HeatSink", "temperature");
    let stored = c_sink * (t_sink - 298.15);
    let to_ambient = last(&r, "Rsa", "heat transferred");
    let losses = metric(&r, "Q1", "average conduction loss")
        + metric(&r, "Q1", "average switching loss")
        + metric(&r, "Dfw", "average conduction loss")
        + metric(&r, "Dfw", "average switching loss")
        + metric(&r, "L1", "average heat dissipation");
    assert!(stored > 0.5 && to_ambient > 0.0, "sink must heat: stored = {stored} J, to ambient = {to_ambient} J");
    assert_rel_close(stored + to_ambient, losses * t_end, 0.005, "sink energy balance");

    let r_w = last(&r, "L1", "winding resistance");
    let t_w = last(&r, "L1", "winding temperature");
    assert_rel_close(r_w, 0.2 * (1.0 + 0.0039 * (t_w - 25.0)), 1e-4, "winding resistance R(T)");
    assert!(r_w > 0.2, "winding resistance must grow with temperature: {r_w}");

    let tj = last(&r, "Q1", "junction temperature");
    assert!(tj > t_sink - 273.15 + 1.0, "IGBT junction {tj} C must be above the sink {} C", t_sink - 273.15);

    let i_l = channel(&r, "L1", "current");
    let tail = &i_l[i_l.len() - 50..];
    let mean = tail.iter().sum::<f64>() / tail.len() as f64;
    assert!(mean > 18.0 && mean < 19.61, "mean load current {mean} A");
}
