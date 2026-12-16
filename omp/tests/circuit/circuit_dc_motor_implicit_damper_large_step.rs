//! DC motor (R_a = 0.5 Ω, L_a = 1.5 mH, k = 0.06 V·s/rad) on a 24 V source turning a Chrono shaft of J = 1e-4 kg·m² with
//! the direct solver. The electromagnetic damping c = k²/R_a = 7.2 mN·m·s/rad gives the explicit exchange a stability limit
//! dt < J/c = J·R_a/k² = 13.9 ms. The shaft damper that holds c implicitly keeps the coupling stable above it: with
//! dt = 20 ms (c·dt/J = 1.44, explicit scheme unstable) the speed converges to the no-load value V/k = 400 rad/s. The
//! transient itself is under-resolved (τ_e = 3 ms, τ_m = 13.9 ms < dt) and overshoots numerically, so the test checks
//! boundedness (peak < 1.3·V/k, observed 457 rad/s = 1.14) and the settled value: within 0.5 % from 0.4 s and 1e-3 relative
//! at the end (1 s; observed 1e-8).

use crate::common::*;

#[test]
fn dc_motor_on_a_light_shaft_is_stable_above_the_explicit_limit() {
    let (v, ra, la, k, j) = (24.0, 0.5, 1.5e-3, 0.06, 1e-4);
    let dt = 0.02;
    assert!(dt > j * ra / (k * k), "dt must exceed the explicit limit {}", j * ra / (k * k));
    let mut m = B::new("DC motor large step", "");
    let src = m.add("el_vsource", "V", 0.0, 0.0, &[("dc", n(v))]);
    let g = m.add("el_ground", "GND", 0.0, 100.0, &[]);
    let mot = m.add(
        "el_dc_motor",
        "Motor",
        150.0,
        0.0,
        &[("preset", ch("Custom")), ("ra", n(ra)), ("la", n(la)), ("k", n(k)), ("j", n(j)), ("b", n(0.0))],
    );
    let sh = m.add("shaft", "Rotor", 300.0, 0.0, &[("inertia", n(j))]);
    m.con(src, "p", mot, "p");
    m.con(src, "n", g, "p");
    m.con(mot, "n", g, "p");
    m.con(mot, "shaft", sh, "shaft");
    let mut p = m.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.solver = Some(omp::model::LinearSolver::SparseLU);
    p.study.t_end = 1.0;
    p.study.dt = dt;
    p.study.out_dt = dt;
    let r = run(&p, 0);
    let w = channel(&r, "Rotor", "speed");
    let w_inf = v / k;
    let peak = w.iter().fold(0.0f64, |a, x| a.max(x.abs()));
    assert!(w.iter().all(|x| x.is_finite()) && peak < 1.3 * w_inf, "peak speed {peak} rad/s vs V/k = {w_inf}");
    for (t, x) in r.time.iter().zip(&w) {
        if *t >= 0.4 {
            assert!(rel(*x, w_inf) < 5e-3, "t = {t}: speed {x} rad/s vs {w_inf}");
        }
    }
    assert!(rel(*w.last().unwrap(), w_inf) < 1e-3, "final speed {} vs {w_inf}", w.last().unwrap());
}
