//! DC motor (circuit) driving a Chrono shaft line: motor shaft J1, 10:1 gear, load shaft J2 with viscous
//! friction b (a second DC machine short-circuited through a resistor: b = k2²/(R2 + R_L)). Referred to the motor: J = J1 + J2/N², B = b/N², and
//! J·L·ω'' + (J·R + L·B)·ω' + (k² + R·B)·ω = k·V, so ω∞ = V·k/(k² + R·B) and, for a small L,
//! τ ≈ J·R/(k² + R·B). The co-simulated speed follows the exact two-pole response within 1 %.

use crate::common::*;

#[test]
fn coupled_dc_motor_gearbox_time_constant() {
    let (v, k, ra, la, j1, j2, bl, nr) = (24.0, 0.06, 0.5, 1e-4, 2e-4, 0.02, 0.05, 10.0);
    let mut b = B::new("gear drive", "");
    let src = b.add("el_vsource", "V", 0.0, 0.0, &[("dc", n(v))]);
    let g = b.add("el_ground", "GND", 0.0, 0.0, &[]);
    let m =
        b.add("el_dc_motor", "Motor", 0.0, 0.0, &[("preset", ch("Custom")), ("ra", n(ra)), ("la", n(la)), ("k", n(k))]);
    let s1 = b.add("shaft", "MotorShaft", 0.0, 0.0, &[("inertia", n(j1))]);
    let gear = b.add("gear", "Gear", 0.0, 0.0, &[("ratio", n(1.0 / nr))]);
    let s2 = b.add("shaft", "LoadShaft", 0.0, 0.0, &[("inertia", n(j2))]);
    // viscous load: a second DC machine as eddy-current brake into a resistor, b = k2²/(R2 + R_L)
    let (k2, r2, rl): (f64, f64, f64) = (0.5, 0.5, 4.5);
    assert_abs_below(k2 * k2 / (r2 + rl), bl, 1e-12, "k2 * k2 / (r2 + rl) vs bl");
    let brake = b.add(
        "el_dc_motor",
        "Brake",
        0.0,
        0.0,
        &[("preset", ch("Custom")), ("ra", n(r2)), ("la", n(1e-5)), ("k", n(k2))],
    );
    let rload = b.add("el_resistor", "RL", 0.0, 0.0, &[("r", n(rl))]);
    b.con(src, "p", m, "p");
    b.con(src, "n", g, "p");
    b.con(m, "n", g, "p");
    b.con(m, "shaft", s1, "shaft");
    b.con(gear, "in", s1, "shaft");
    b.con(gear, "out", s2, "shaft");
    b.con(brake, "shaft", s2, "shaft");
    b.con(brake, "p", rload, "p");
    b.con(brake, "n", g, "p");
    b.con(rload, "n", g, "p");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 0.3;
    p.study.dt = 5e-4;
    p.study.out_dt = 5e-3;
    let r = run(&p, 0);
    let (jm, bm) = (j1 + j2 / (nr * nr), bl / (nr * nr));
    let (a2, a1, a0) = (jm * la, jm * ra + la * bm, k * k + ra * bm);
    let disc = (a1 * a1 - 4.0 * a2 * a0).sqrt();
    let (p1, p2) = ((-a1 + disc) / (2.0 * a2), (-a1 - disc) / (2.0 * a2));
    let winf = v * k / a0;
    let w_ex = |t: f64| winf * (1.0 + (p2 * (p1 * t).exp() - p1 * (p2 * t).exp()) / (p1 - p2));
    let w = channel(&r, "MotorShaft", "speed");
    let err = r.time.iter().zip(&w).map(|(t, x)| (x - w_ex(*t)).abs()).fold(0.0, f64::max) / winf;
    let wl = last(&r, "LoadShaft", "speed");
    println!("ω∞ {winf} rad/s, τ ≈ {} s, final {} / load {wl}, max error {err}", jm * ra / a0, w.last().unwrap());
    assert!(err < 0.01, "max deviation {err} of ω∞");
    assert_rel_below(wl * nr, *w.last().unwrap(), 1e-3, "load speed x ratio vs motor speed");
    assert_rel_below(*w.last().unwrap(), winf, 5e-3, "final motor speed vs w_inf");
}
