//! Electro-thermal self-heating of a circuit component with temperature feedback: a 24 V source on a 4.8 Ω resistor
//! with a thermal node, C·dT/dt = P − (T − T_amb)/R_th with R(T) = R0·(1 + α·ΔT), α = 0.004 /K, C = 60 J/K, run for
//! 300 s (R_th = 0.6 and 0.2 K/W). With feedback the steady state solves ΔT·(1 + α·ΔT) = V²·R_th/R0, i.e.
//! ΔT = (−1 + sqrt(1 + 4·α·k))/(2·α) with k = V²·R_th/R0 (R_th = 0.6: k = 72 K, ΔT = 58.4 K). Tolerances: 0.5 K on
//! the temperature (the transient has settled after 300 s, several thermal time constants of 12 … 36 s), 0.5 %
//! relative on the resistance; the power sags below the cold value 120 W because the resistance grew.

use crate::common::*;

#[test]
fn resistor_heating_with_feedback_reaches_the_fixed_point() {
    for r_th in [0.6, 0.2] {
        let alpha = 0.004;
        let r = run(&self_heating_heater(alpha, r_th), 0);
        let k = 24.0f64.powi(2) * r_th / 4.8;
        let dt = (-1.0 + (1.0 + 4.0 * alpha * k).sqrt()) / (2.0 * alpha);
        let t = last(&r, "H1", "temperature");
        assert!((t - (25.0 + dt)).abs() < 0.5, "R_th = {r_th}: {t} vs {}", 25.0 + dt);
        let res = last(&r, "H1", "resistance");
        assert_rel_below(res, 4.8 * (1.0 + alpha * dt), 5e-3, "heater resistance vs 4.8 (1 + alpha dT)");
        // the power sags below the cold value because the resistance grew
        assert!(last(&r, "H1", "power") < 120.0);
    }
}
