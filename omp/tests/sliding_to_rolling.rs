//! A solid sphere launched sliding (v0, no spin) on a level floor with friction μ: it decelerates at
//! μ·g until it rolls at t* = 2·v0/(7·μ·g), then rolls on at v = 5·v0/7 (friction example, NSC).

mod common;
use common::*;

#[test]
fn sliding_to_rolling() {
    let p = demo_id("friction");
    let r = run(&p, 0);
    let (v0, g) = (3.0, 9.81);
    for mu in [0.05f64, 0.2, 0.6] {
        let name = format!("Ball_mu{mu}");
        let vx = channel(&r, &name, "velocity x");
        let ts = 2.0 * v0 / (7.0 * mu * g);
        let at = |t: f64| r.time.iter().position(|x| *x >= t - 1e-9).unwrap();
        if ts < 1.8 {
            let v = *vx.last().unwrap();
            assert!(rel(v, 5.0 * v0 / 7.0) < 1e-2, "μ = {mu}: rolling speed {v} vs {}", 5.0 * v0 / 7.0);
        }
        // while sliding: v = v0 − μ·g·t
        let t = 0.5 * ts.min(1.9);
        let v = vx[at(t)];
        assert!(rel(v, v0 - mu * g * r.time[at(t)]) < 1e-2, "μ = {mu}: sliding speed {v} at {t} s");
    }
}
