//! Permanent-magnet DC motor switched onto 24 V (built-in rotor mechanics, no load, no friction): the speed
//! obeys J·L·ω'' + J·R·ω' + k²·ω = k·V, i = J·ω'/k. With J = 10⁻⁴ kg·m², R = 0.5 Ω, L = 1.5 mH, k = 0.06 the
//! roots s₁,₂ of J·L·s² + J·R·s + k² are real (τ_e = 3 ms, τ_m = J·R/k² = 13.9 ms):
//! ω(t) = (V/k)·[1 + (s₂·e^{s₁t} − s₁·e^{s₂t})/(s₁ − s₂)], i(t) = (J/k)·(V/k)·s₁s₂·(e^{s₁t} − e^{s₂t})/(s₁ − s₂).

use crate::common::*;

#[test]
fn dc_motor_step_response() {
    let (v, ra, la, k, j) = (24.0, 0.5, 1.5e-3, 0.06, 1e-4);
    let mut b = B::new("dc step", "");
    let src = b.add("el_vsource", "V", 0.0, 0.0, &[("dc", n(v))]);
    let g = b.add("el_ground", "GND", 0.0, 0.0, &[]);
    let m = b.add(
        "el_dc_motor",
        "Motor",
        0.0,
        0.0,
        &[("preset", ch("Custom")), ("ra", n(ra)), ("la", n(la)), ("k", n(k)), ("j", n(j)), ("b", n(0.0))],
    );
    b.con(src, "p", m, "p");
    b.con(src, "n", g, "p");
    b.con(m, "n", g, "p");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 0.1;
    p.study.dt = 2e-5;
    p.study.out_dt = 2e-4;
    let r = run(&p, 0);
    let (a2, a1, a0) = (j * la, j * ra, k * k);
    let disc = (a1 * a1 - 4.0 * a2 * a0).sqrt();
    let (s1, s2) = ((-a1 + disc) / (2.0 * a2), (-a1 - disc) / (2.0 * a2));
    let winf = v / k;
    let w_ex = |t: f64| winf * (1.0 + (s2 * (s1 * t).exp() - s1 * (s2 * t).exp()) / (s1 - s2));
    let i_ex = |t: f64| j / k * winf * s1 * s2 * ((s1 * t).exp() - (s2 * t).exp()) / (s1 - s2);
    let i_pk = (0..2000).map(|q| i_ex(q as f64 * 5e-5)).fold(0.0, f64::max);
    let (w, i) = (channel(&r, "Motor", "speed"), channel(&r, "Motor", "armature current"));
    let (mut ew, mut ei) = (0.0f64, 0.0f64);
    for (q, t) in r.time.iter().enumerate() {
        ew = ew.max((w[q] - w_ex(*t)).abs() / winf);
        ei = ei.max((i[q] - i_ex(*t)).abs() / i_pk);
    }
    println!("max speed error {ew}, max current error {ei} (peak current {i_pk} A)");
    assert!(ew < 0.01 && ei < 0.01, "speed error {ew}, current error {ei}");
}
