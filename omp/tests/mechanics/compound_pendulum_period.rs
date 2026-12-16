//! Mirrors the single-link case of Chrono's btest_CH_pendulums: a rod hinged at one end swings
//! with the small-amplitude period of a compound pendulum, T = 2π·√(I_O / (m·g·d)).

use crate::common::*;

#[test]
fn compound_pendulum_period() {
    let (l, w) = (1.0f64, 0.05f64);
    let amp = 3.0f64; // degrees
    let mut bld = B::new("pendulum", "");
    let gnd = bld.add("ground", "Ground", 0.0, 0.0, &[]);
    let th = amp.to_radians();
    let rod = bld.add(
        "body",
        "Rod",
        200.0,
        0.0,
        &[
            ("density", n(1000.0)),
            ("pos", v3(0.5 * l * th.sin(), 0.0, -0.5 * l * th.cos())),
            ("rot", v3(0.0, amp, 0.0)),
        ],
    );
    bld.set_geom(rod, box_asset("Rod", [0.0; 3], [w, w, l], [0.0; 3]));
    let h = bld.add(
        "revolute",
        "Hinge",
        100.0,
        0.0,
        &[("loc_mode", ch("Absolute")), ("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 1.0, 0.0))],
    );
    bld.con(h, "A", rod, "frame");
    bld.con(h, "B", gnd, "frame");
    let mut p = bld.p;
    p.study.t_end = 8.0;
    p.study.dt = 1e-3;
    p.study.out_dt = 2e-3;
    p.study.integrator = Integrator::Hht;
    let r = run(&p, 0);
    let x = channel(&r, "Rod", "position x");
    let t_num = period(&r.time, &x, 0.0);
    // I about the hinge: m(l² + w²)/12 + m(l/2)²; finite amplitude correction 1 + θ²/16
    let io_over_m = (l * l + w * w) / 12.0 + 0.25 * l * l;
    let t_exact = 2.0 * std::f64::consts::PI * (io_over_m / (9.81 * 0.5 * l)).sqrt() * (1.0 + th * th / 16.0);
    assert!(rel(t_num, t_exact) < 5e-3, "{t_num} vs {t_exact}");
}
