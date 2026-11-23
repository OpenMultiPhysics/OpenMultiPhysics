//! Closed–closed air pipe of length L: the fundamental resonance is c/(2L), the pressure period
//! 2L/c. The air column is excited by a short burst and rings freely afterwards.

mod common;
use common::*;

#[test]
fn organ_pipe_period_is_2l_over_c() {
    let p = demo_id("gas_organ_pipe");
    let r = run(&p, 0);
    let mech = omp::gas::thermo::load("gri30.yaml", "").unwrap();
    let y = mech.y_of_x("O2:1, N2:3.76").unwrap();
    let c = mech.mix(&y).sound(293.15);
    let l = 1.0;
    let y03 = channel(&r, "Pipe", "pressure @ 0.3 m");
    let amp = y03.iter().cloned().fold(f64::MIN, f64::max) - y03.iter().cloned().fold(f64::MAX, f64::min);
    assert!(amp > 100.0, "the burst should excite the pipe: peak-to-peak {amp} Pa");
    // free ringing after the burst (3 cycles ≈ 17 ms)
    let t = period(&r.time, &y03, 0.03);
    assert!(rel(t, 2.0 * l / c) < 0.025, "period {t} s vs 2L/c = {} s", 2.0 * l / c);
    // the middle of the pipe is a pressure node of the fundamental: much smaller signal there
    let y05 = channel(&r, "Pipe", "pressure @ 0.5 m");
    let amp05 = y05.iter().cloned().fold(f64::MIN, f64::max) - y05.iter().cloned().fold(f64::MAX, f64::min);
    assert!(amp05 < 0.4 * amp, "pressure node at 0.5 m: {amp05} Pa vs {amp} Pa at 0.3 m");
}
