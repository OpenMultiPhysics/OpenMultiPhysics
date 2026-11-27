//! Universal (Cardan) joint between shafts at β = 30°: with the input turning at ω1 the output
//! speed is ω2 = ω1·cos β / (1 − sin²β·sin²θ1), between ω1·cos β and ω1 / cos β, twice per turn
//! (θ1: input angle from the position where the input cross arm is normal to the plane of the shafts).

mod common;
use common::*;

#[test]
fn cardan_joint_speed() {
    let p = demo_id("ujoint");
    let r = run(&p, 0);
    let w1 = std::f64::consts::PI;
    let beta = 30f64.to_radians();
    let w2 = channel(&r, "OutputShaft", "angular speed |ω|");
    let th = channel(&r, "InputShaft", "orientation roll (X)");
    let mut worst: f64 = 0.0;
    for k in 0..r.time.len() {
        if r.time[k] < 0.2 {
            continue;
        }
        let t1 = th[k].to_radians();
        let exact = w1 * beta.cos() / (1.0 - beta.sin().powi(2) * t1.sin().powi(2));
        worst = worst.max(rel(w2[k], exact));
    }
    let (lo, hi) = w2.iter().skip(20).fold((f64::INFINITY, 0.0f64), |a, x| (a.0.min(*x), a.1.max(*x)));
    assert!(rel(hi, w1 / beta.cos()) < 5e-3 && rel(lo, w1 * beta.cos()) < 5e-3, "output speed range [{lo}, {hi}]");
    assert!(worst < 5e-3, "Cardan law: worst relative error {worst}");
}
