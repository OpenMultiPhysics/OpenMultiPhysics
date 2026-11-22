//! Series RLC step response against the closed-form solution (underdamped, ζ = 0.5).

mod common;
use common::*;
use omp::circuit::calc;

#[test]
fn rlc_step_response() {
    let (r_, l, c, v) = (10.0, 1e-3, 1e-5, 10.0);
    let p = demo_id("el_rlc_step");
    let res = run(&p, 0);
    let vc = channel(&res, "C1", "voltage");
    for (t, y) in res.time.iter().zip(&vc) {
        let exact = calc::rlc_step_capacitor_voltage(r_, l, c, v, *t);
        assert!((y - exact).abs() < 0.05, "t = {t}: {y} vs {exact}");
    }
    // overshoot exp(−πζ/√(1 − ζ²)) and ringing period 1/f_d
    let zeta = calc::rlc_series_zeta(r_, l, c);
    let overshoot = (-std::f64::consts::PI * zeta / (1.0 - zeta * zeta).sqrt()).exp();
    let peak = vc.iter().cloned().fold(0.0, f64::max);
    assert!(((peak / v - 1.0) - overshoot).abs() < 0.01, "overshoot {} vs {overshoot}", peak / v - 1.0);
    let fd = calc::rlc_damped_freq(r_, l, c);
    let t_num = period(&res.time, &vc, 1e-4);
    assert!(rel(t_num, 1.0 / fd) < 0.03, "period {t_num} vs {}", 1.0 / fd);
}
