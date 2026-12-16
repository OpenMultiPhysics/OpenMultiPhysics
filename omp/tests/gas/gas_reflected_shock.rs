//! Air moving at u1 = 100 m/s into the closed end of a pipe stops behind a reflected shock. Rankine–Hugoniot for a
//! wall (piston) shock: u1 = (p2 − p1)·√(2 / (ρ1·((γ+1)·p2 + (γ−1)·p1))), so p2 follows from u1 and the state ahead.

use crate::common::*;

#[test]
fn reflected_shock_pressure_at_a_closed_end() {
    let (p1, t1, u1) = (1.0e5, 300.0, 100.0);
    let mut b = B::new("reflected shock", "");
    b.add(
        "gas_pipe",
        "Pipe",
        0.0,
        0.0,
        &[
            ("length", n(1.0)),
            ("d_a", n(0.05)),
            ("d_b", n(0.05)),
            ("ncells", i(500)),
            ("friction", ch("Frictionless")),
            ("p0", n(p1)),
            ("T0", n(t1)),
            ("u0", n(u1)),
            ("probes", Value::Text("0.9".into())),
        ],
    );
    b.add("gas_setup", "GasSetup", 0.0, 200.0, &[("species_out", Value::Text(String::new()))]);
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 8e-4;
    s.dt = 2e-6;
    s.out_dt = 2e-5;
    let r = run(&b.p, 0);
    let mech = omp::gas::thermo::load("gri30.yaml", "").unwrap();
    let mix = mech.mix(&mech.y_of_x("O2:1, N2:3.76").unwrap());
    let g = mix.gamma(t1);
    let rho1 = p1 / (mix.r * t1);
    let f = |p2: f64| (p2 - p1) * (2.0 / (rho1 * ((g + 1.0) * p2 + (g - 1.0) * p1))).sqrt() - u1;
    let (mut lo, mut hi) = (p1, 5.0 * p1);
    for _ in 0..100 {
        let m = 0.5 * (lo + hi);
        if f(m) > 0.0 { hi = m } else { lo = m }
    }
    let p2 = 0.5 * (lo + hi);
    // the shock leaves the wall at ≈ 270 m/s: the probe 0.1 m from the wall is behind it after ≈ 0.4 ms
    let pr = last(&r, "Pipe", "pressure @ 0.9 m");
    assert!(rel(pr, p2) < 0.015, "pressure behind the reflected shock {pr} Pa vs {p2} Pa");
    assert!(rel(last(&r, "Pipe", "pressure b"), p2) < 0.015, "wall pressure {} Pa", last(&r, "Pipe", "pressure b"));
    assert!(
        last(&r, "Pipe", "velocity b").abs() < 5.0,
        "gas at the wall at rest: {} m/s",
        last(&r, "Pipe", "velocity b")
    );
}
