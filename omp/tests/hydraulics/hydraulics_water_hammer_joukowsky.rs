//! Water hammer (example hyd_water_hammer): Joukowsky pressure rise and the period of the pressure wave.
//!
//! A valve at the end of a pipe (L = 100 m) closes in 10 ms, much faster than 2L/a = 0.148 s. Joukowsky (1898):
//!   dp = rho a v0,   period T = 4 L/a.
//! v0 and a are read from the model (a from the Korteweg formula for the steel pipe, adjusted by the integer reach
//! count of the characteristics grid, within 0.5 %). Tolerance of dp 3 % (the closure takes 10 ms of the
//! 74 ms propagation to the reservoir and the friction head is lost), of the period 4 % (crossings of the mean of a
//! square wave that decays by friction).

use crate::common::*;

#[test]
fn water_hammer_joukowsky() {
    let p = demo_id("hyd_water_hammer");
    let r = run(&p, 0);
    let pout = channel(&r, "Pipe", "outlet pressure");
    let i0 = r.time.iter().position(|&t| t >= 0.09).unwrap();
    let (p0, v0) = (pout[i0], channel(&r, "Pipe", "velocity")[i0]);
    let a = last(&r, "Pipe", "wave speed");
    assert!(a > 1250.0 && a < 1450.0, "wave speed {a}");
    let pmax = pout.iter().cloned().fold(0.0, f64::max);
    let expected = 999.0 * a * v0;
    assert!(rel(pmax - p0, expected) < 0.03, "rise {} Pa vs rho a v = {expected} Pa (v0 {v0}, a {a})", pmax - p0);
    let pmin_after = pout.iter().zip(&r.time).filter(|(_, t)| **t > 0.2).map(|(p, _)| *p).fold(f64::INFINITY, f64::min);
    assert!(rel(p0 - pmin_after, expected) < 0.08, "the reflected wave lowers the pressure by {} Pa vs {expected} Pa", p0 - pmin_after);
    let t_period = period(&r.time, &pout, 0.12);
    let t_exact = 4.0 * 100.0 / a;
    assert!(rel(t_period, t_exact) < 0.04, "period {t_period} s vs 4L/a = {t_exact} s");
}
