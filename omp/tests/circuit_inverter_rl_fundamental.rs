//! Three-phase inverter (SPWM, switching model) into a star R-L load: the fundamental phase current is
//! m·V_dc/2 / |R + jωL| (no dead time; a few percent lower for the IGBT drops).

mod common;
use common::*;

#[test]
fn inverter_rl_fundamental() {
    let mut p = demo_id("el_inverter_rl");
    let inv = p.components.iter().find(|c| c.name == "Inverter").unwrap().id;
    p.set(inv, "dead", n(0.0));
    let r = run(&p, 0);
    let i = channel(&r, "La", "current");
    // Fourier coefficient at 50 Hz over the last two cycles
    let (t_a, w) = (0.06 - 0.04, 2.0 * std::f64::consts::PI * 50.0);
    let (mut sc, mut ss, mut cnt) = (0.0, 0.0, 0.0);
    for (t, y) in r.time.iter().zip(&i) {
        if *t >= t_a - 1e-9 {
            sc += y * (w * t).cos();
            ss += y * (w * t).sin();
            cnt += 1.0;
        }
    }
    let amp = 2.0 / cnt * sc.hypot(ss);
    let z = (10.0f64.powi(2) + (w * 20e-3).powi(2)).sqrt();
    let expected = 0.8 * 400.0 / 2.0 / z;
    assert!(rel(amp, expected) < 0.08, "fundamental {amp} vs {expected}");
    // losses of the devices are reported and the junction temperature rose
    assert!(last(&r, "Inverter", "total total loss (average)") > 5.0);
    assert!(last(&r, "Inverter", "total peak junction temperature") > 25.0);
}
