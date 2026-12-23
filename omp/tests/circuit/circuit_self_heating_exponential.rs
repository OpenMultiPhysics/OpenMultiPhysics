//! Electro-thermal self-heating of a circuit component without temperature feedback: a 24 V source on a 4.8 Ω resistor
//! with a thermal node, C·dT/dt = P − (T − T_amb)/R_th with R(T) = R0·(1 + α·ΔT) and α = 0 (C = 60 J/K,
//! R_th = 0.6 K/W, T_amb = 25 °C). The power is constant, P = V²/R = 120 W, and the rise is
//! T_amb + P·R_th·(1 − exp(−t/τ)), τ = R_th·C = 36 s. Run for 300 s (8.3 τ) at dt = 0.05 s. Tolerances: 0.05 K
//! against the closed form at every output sample (time step), 1e-6 relative on the power.

use crate::common::*;

#[test]
fn resistor_heating_without_feedback_is_exponential() {
    let (r_th, c) = (0.6, 60.0);
    let r = run(&self_heating_heater(0.0, r_th), 0);
    let t = channel(&r, "H1", "temperature");
    let p = 24.0 * 24.0 / 4.8;
    for (time, temp) in r.time.iter().zip(&t) {
        let exact = 25.0 + p * r_th * (1.0 - (-time / (r_th * c)).exp());
        assert!((temp - exact).abs() < 0.05, "t = {time}: {temp} vs {exact}");
    }
    assert_rel_below(last(&r, "H1", "power"), p, 1e-6, "heater power");
}
