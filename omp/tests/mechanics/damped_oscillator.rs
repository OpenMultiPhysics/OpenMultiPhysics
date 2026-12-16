//! Mass on a linear spring-damper: damped natural frequency ω_d = ω_n·√(1 − ζ²) and
//! logarithmic decrement δ = 2πζ/√(1 − ζ²).

use crate::common::*;

#[test]
fn damped_oscillator() {
    let (m, k, c) = (2.0f64, 800.0f64, 4.0f64);
    let mut bld = B::new("oscillator", "");
    let gnd = bld.add("ground", "Ground", 0.0, 0.0, &[]);
    let mass = bld.add(
        "body",
        "Mass",
        200.0,
        0.0,
        &[("mass", n(m)), ("inertia", v3(0.01, 0.01, 0.01)), ("pos", v3(0.0, 0.0, -0.45))],
    );
    let sp = bld.add(
        "tsda",
        "Spring",
        100.0,
        0.0,
        &[("pa", v3(0.0, 0.0, -0.45)), ("pb", v3(0.0, 0.0, 0.0)), ("k", n(k)), ("c", n(c)), ("l0", n(0.5))],
    );
    bld.con(sp, "A", mass, "frame");
    bld.con(sp, "B", gnd, "frame");
    let pr = bld.add("prismatic", "Guide", 100.0, 100.0, &[("axis", v3(0.0, 0.0, 1.0))]);
    bld.con(pr, "A", mass, "frame");
    bld.con(pr, "B", gnd, "frame");
    let mut p = bld.p;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 3.0;
    p.study.dt = 2e-4;
    p.study.out_dt = 1e-3;
    p.study.integrator = Integrator::Hht;
    let r = run(&p, 0);
    let z = channel(&r, "Mass", "position z");
    let wn = (k / m).sqrt();
    let zeta = c / (2.0 * (k * m).sqrt());
    let wd = wn * (1.0 - zeta * zeta).sqrt();
    let t_num = period(&r.time, &z, 0.0);
    assert!(rel(t_num, 2.0 * std::f64::consts::PI / wd) < 5e-3, "period {t_num}");
    // successive positive peaks of the deviation from the rest length (z = −0.5)
    let dev: Vec<f64> = z.iter().map(|v| v + 0.5).collect();
    let peaks: Vec<f64> = dev.windows(3).filter(|w| w[1] > w[0] && w[1] >= w[2] && w[1] > 0.0).map(|w| w[1]).collect();
    assert!(peaks.len() >= 4, "{peaks:?}");
    let dec = (peaks[0] / peaks[3]).ln() / 3.0;
    let dec_exact = 2.0 * std::f64::consts::PI * zeta / (1.0 - zeta * zeta).sqrt();
    assert!(rel(dec, dec_exact) < 0.03, "log decrement {dec} vs {dec_exact}");
}
