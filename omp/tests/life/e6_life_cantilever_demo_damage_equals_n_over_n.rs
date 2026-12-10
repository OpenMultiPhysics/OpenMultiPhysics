//! Example 'life_cantilever_fatigue': a tip stiffness 3EI/L^3 = 19911 N/m driven +-5 mm at 10 Hz for 2 s. Root stress amplitude
//! 280 MPa (2.8125e6 Pa/N times the force), Basquin sigma_a = 900 MPa (2N)^-0.09: N = 215398 cycles, the sampled history is
//! 19.5 full cycles of range 560 MPa and two half cycles, so D = 19.5 / N = 9.053e-5 and the life is 2 s / D = 6.1 h.
//! The damage goes with the amplitude to the power 1/0.09 = 11.1, so the 0.012 % overshoot of the position tracking of the
//! solver at the step of 0.25 ms (0.2 % at 1 ms, second order in the step) gives +0.14 % damage: the bound is 1 %.

use crate::common::*;
use crate::{metric, run_life};

#[test]
fn rainflow_damage_equals_n_over_n() {
    let res = run_life(&demo_id("life_cantilever_fatigue"));
    let f = channel(&res, "Cantilever", "force");
    let fmax = f.iter().cloned().fold(0.0f64, |a, b| a.max(b.abs()));
    assert!(rel(fmax, 19911.111 * 0.005) < 5e-3, "force amplitude {fmax} N");
    let nf = 0.5 * (280e6f64 / 900e6).powf(-1.0 / 0.09);
    let d = metric(&res, "FatigueMonitor", "damage");
    assert!(rel(d, 19.5 / nf) < 0.01, "damage {d} vs {}", 19.5 / nf);
    let n = metric(&res, "FatigueMonitor", "cycles counted");
    assert!((n - 20.5).abs() <= 0.5, "cycles counted {n}");
    assert!(rel(metric(&res, "FatigueMonitor", "max stress range"), 560e6) < 5e-3);
    assert!(rel(metric(&res, "FatigueMonitor", "life") * 3600.0, 2.0 / d) < 1e-6);
}
