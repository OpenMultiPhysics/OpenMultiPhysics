//! DC motor on a 24 V source whose Chrono flywheel starts above the no-load speed (ω₀ = 600 rad/s > V/k = 400 rad/s): the
//! machine is a generator, the current reverses and power flows back into the source until the flywheel reaches V/k.
//! Machine k = 0.06 N·m/A (V·s/rad), R_a = 0.5 Ω, L_a = 0.1 mH, flywheel J = 2·10⁻³ kg·m², no friction.
//! With the electrical lag L_a/R_a = 0.2 ms neglected against τ = J·R_a/k² = 0.278 s: J·ω' = k·i, i = (V − k·ω)/R_a, so
//! ω(t) = V/k + (ω₀ − V/k)·exp(−t/τ), i(0) = (V − k·ω₀)/R_a = −24 A, and the charge returned is ∫i dt = −(J/k)·(ω₀ − ω(t));
//! the source energy ∫V·i dt = V·(J/k)·(ω(t) − ω₀) < 0 (−159 J after 5 τ, −160 J at the limit).
//! Power split of the machine at every sample (after 5 ms): p_el = p_cu + T_e·ω + L_a·i·di/dt, with T_e·ω < 0 (shaft power
//! in), p_el < 0 (power into the source), copper loss > 0.
//! Tolerances: ω(t) within 1 % of the 200 rad/s excursion (staggered shaft exchange of one 0.5 ms step against τ = 278 ms
//! is 0.2 %; neglected electrical lag ≈ 0.1 %); source energy 1.5 %; the instantaneous power split 2 % of |p_el|
//! (the L_a·i·di/dt term is ≤ 0.3 % of p_el after 5 ms and has the right order of magnitude).

use crate::common::*;

#[test]
fn overdriven_dc_motor_returns_power_to_the_source() {
    let (v, k, ra, la, j, w0) = (24.0, 0.06, 0.5, 1e-4, 2e-3, 600.0);
    let mut b = B::new("dc regeneration", "");
    let src = b.add("el_vsource", "V", 0.0, 0.0, &[("dc", n(v))]);
    let am = b.add("el_ammeter", "Supply", 0.0, 0.0, &[]);
    let g = b.add("el_ground", "GND", 0.0, 0.0, &[]);
    let m =
        b.add("el_dc_motor", "Motor", 0.0, 0.0, &[("preset", ch("Custom")), ("ra", n(ra)), ("la", n(la)), ("k", n(k))]);
    let sh = b.add("shaft", "Flywheel", 0.0, 0.0, &[("inertia", n(j)), ("speed0", n(w0))]);
    b.con(src, "p", am, "p");
    b.con(am, "n", m, "p");
    b.con(src, "n", g, "p");
    b.con(m, "n", g, "p");
    b.con(m, "shaft", sh, "shaft");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    let tau = j * ra / (k * k);
    p.study.t_end = 5.0 * tau;
    p.study.dt = 5e-4;
    p.study.out_dt = 5e-4;
    let r = run(&p, 0);

    let w = channel(&r, "Flywheel", "speed");
    let w_inf = v / k;
    let dw = w0 - w_inf;
    for (t, wm) in r.time.iter().zip(&w) {
        let exact = w_inf + dw * (-t / tau).exp();
        assert!((wm - exact).abs() < 0.01 * dw, "t = {t}: speed {wm} rad/s vs {exact} rad/s");
    }
    // signs of the flows: the armature current is negative from the start, the supply takes power back
    let (i_arm, p_el, p_cu, p_mech) = (
        channel(&r, "Motor", "armature current"),
        channel(&r, "Motor", "electrical power"),
        channel(&r, "Motor", "copper loss"),
        channel(&r, "Motor", "mechanical power"),
    );
    let i_sup = channel(&r, "Supply", "current");
    let i0 = (v - k * w0) / ra;
    let q1 = r.time.iter().position(|t| *t >= 5e-3).unwrap();
    assert!(
        (i_arm[q1] - (v - k * w[q1]) / ra).abs() < 0.02 * i0.abs(),
        "armature current {} A vs {} A",
        i_arm[q1],
        (v - k * w[q1]) / ra
    );
    for q in q1..r.time.len() - 1 {
        assert!(
            i_arm[q] < 0.0 && i_sup[q] < 0.0,
            "t = {}: current must flow back into the source: motor {} A, supply {} A",
            r.time[q],
            i_arm[q],
            i_sup[q]
        );
        assert!(
            rel(i_sup[q], i_arm[q]) < 1e-4,
            "t = {}: supply current {} A vs armature current {} A",
            r.time[q],
            i_sup[q],
            i_arm[q]
        );
        assert!(
            p_el[q] < 0.0 && p_mech[q] < 0.0 && p_cu[q] > 0.0,
            "t = {}: p_el {} W, p_mech {} W, p_cu {} W",
            r.time[q],
            p_el[q],
            p_mech[q],
            p_cu[q]
        );
        assert!(
            (p_el[q] - p_cu[q] - p_mech[q]).abs() < 0.02 * p_el[q].abs(),
            "t = {}: p_el {} W vs p_cu + p_mech = {} W",
            r.time[q],
            p_el[q],
            p_cu[q] + p_mech[q]
        );
    }
    // energy returned to the source
    let e_src = last(&r, "Supply", "energy");
    let w_end = w[w.len() - 1];
    let e_ref = v * (j / k) * (w_end - w0);
    assert!(e_src < 0.0, "supply energy {e_src} J must be negative (power returned)");
    assert!(rel(e_src, e_ref) < 1.5e-2, "supply energy {e_src} J vs V·J/k·(ω_end − ω₀) = {e_ref} J");
}
