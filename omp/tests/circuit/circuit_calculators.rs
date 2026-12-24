//! Circuit calculators against hand calculations.

use crate::common::assert_abs_below;
use omp::circuit::calc::*;

#[test]
fn calculators() {
    assert_abs_below(series(&[1e3, 2e3, 3e3]), 6e3, 1e-9, "series(&[1e3, 2e3, 3e3])");
    assert_abs_below(parallel(&[1e3, 1e3]), 500.0, 1e-9, "parallel(&[1e3, 1e3])");
    assert_abs_below(divider_vout(10.0, 1e3, 1e3), 5.0, 1e-12, "divider_vout(10.0, 1e3, 1e3)");
    assert_abs_below(divider_r2(10.0, 2.5, 3e3), 1e3, 1e-9, "divider_r2(10.0, 2.5, 3e3)");
    assert_abs_below(current_divider(3.0, 1.0, 2.0), 2.0, 1e-12, "current_divider(3.0, 1.0, 2.0)");
    assert_abs_below(rc_cutoff(1e3, 1e-6), 159.154943, 1e-5, "rc_cutoff(1e3, 1e-6)");
    assert_abs_below(rc_r_for_cutoff(159.154943, 1e-6), 1e3, 1e-3, "rc_r_for_cutoff(159.154943, 1e-6)");
    assert_abs_below(rise_time(1e-3), 2.197e-3, 1e-6, "rise_time(1e-3)");
    assert_abs_below(lc_resonance(1e-3, 1e-5), 1591.549, 1e-2, "lc_resonance(1e-3, 1e-5)");
    assert_abs_below(rlc_series_q(10.0, 1e-3, 1e-5), 1.0, 1e-12, "rlc_series_q(10.0, 1e-3, 1e-5)");
    assert_abs_below(rlc_series_zeta(10.0, 1e-3, 1e-5), 0.5, 1e-12, "rlc_series_zeta(10.0, 1e-3, 1e-5)");
    assert_abs_below(xc(50.0, 1e-6), 3183.0989, 1e-3, "xc(50.0, 1e-6)");
    assert_abs_below(three_phase_power(400.0, 10.0, 0.8), 5542.56, 0.01, "three_phase_power(400.0, 10.0, 0.8)");
    assert_abs_below(led_resistor(5.0, 2.0, 0.015), 200.0, 1e-9, "led_resistor(5.0, 2.0, 0.015)");
    // buck: D = 0.5, ripple (24 − 12)·0.5/(60 µH·100 kHz) = 1 A
    let (d, di, _) = buck(24.0, 12.0, 60e-6, 47e-6, 100e3);
    assert!((d - 0.5).abs() < 1e-12 && (di - 1.0).abs() < 1e-9);
    assert_abs_below(buck_inductance(24.0, 12.0, 100e3, 1.0), 60e-6, 1e-12, "buck_inductance(24.0, 12.0, 100e3, 1.0)");
    let (d, di, dv) = boost(12.0, 24.0, 2.4, 100e-6, 100e-6, 100e3);
    assert!((d - 0.5).abs() < 1e-12 && (di - 0.6).abs() < 1e-9 && (dv - 0.12).abs() < 1e-9);
    // second-order Butterworth ladder: g1 = g2 = √2
    let lad = butterworth_ladder(2, 1e3 / (2.0 * std::f64::consts::PI), 1.0);
    assert!((lad[0].1 - 2f64.sqrt() * 1e-3).abs() < 1e-9 && !lad[0].0 && lad[1].0);
    assert_abs_below(db20(10.0), 20.0, 1e-12, "db20(10.0)");
}
