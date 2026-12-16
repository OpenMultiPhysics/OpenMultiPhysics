//! Helmholtz resonator component with and without the neck end corrections: the cavity rings at
//! f = c/(2π)·√(A/L_eff·(1/V + 1/V_r)), with L_eff = L + 0.85 r (flanged cavity end) + 0.61 r (open end at the pipe)
//! when the end corrections are on and L_eff = L when they are off (component help; Kinsler et al., Fundamentals of
//! Acoustics, ch. 10; Levine & Schwinger 1948 for the 0.61 r unflanged end).
//!
//! Setup: cavity V = 1 L behind a neck L = 50 mm, d = 25 mm (A = 4.909·10⁻⁴ m², r = 12.5 mm), 300 K air; the neck opens
//! into a 100 L receiver that starts 2 kPa above the cavity. The receiver is not infinite, so its compliance adds to the
//! spring: 1/V → 1/V + 1/V_r (+1 % in ω²). With c = 347.8 m/s:
//!   L_eff = 68.25 mm -> 149.2 Hz;   L_eff = 50 mm -> 174.3 Hz.
//! The ringing frequency is read from the mean-crossings of the cavity pressure. Tolerance 2 % on each frequency (the
//! 1D finite-volume neck of 6 cells adds gas compressibility and numerical dispersion of the order of 0.5 %; observed
//! deviations are below 0.5 %) and 1.5 % on the ratio f_off/f_on = √(L_eff/L) = 1.168, in which the common numerical
//! errors cancel and which only the end corrections determine.

use crate::common::*;

const V: f64 = 1.0e-3;
const V_R: f64 = 0.1;
const NECK_L: f64 = 0.05;
const NECK_D: f64 = 0.025;

fn ring_frequency(end_corr: bool) -> f64 {
    let mut b = B::new("Helmholtz resonator", "");
    let h = b.add(
        "gas_helmholtz",
        "Resonator",
        0.0,
        0.0,
        &[
            ("v", n(V)),
            ("neck_l", n(NECK_L)),
            ("neck_d", n(NECK_D)),
            ("end_corr", Value::Bool(end_corr)),
            ("ncells", i(6)),
            ("T0", n(300.0)),
        ],
    );
    let rec =
        b.add("gas_volume", "Receiver", 200.0, 0.0, &[("v", n(V_R)), ("p0", n(101325.0 + 2000.0)), ("T0", n(300.0))]);
    b.con(h, "node", rec, "a");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.2;
    s.dt = 1e-4;
    s.out_dt = 1e-4;
    let r = run(&b.p, 0);
    let pc = channel(&r, "Resonator", "cavity pressure");
    // the cavity must swing around the equilibrium pressure, not creep towards it
    let (lo, hi) = pc.iter().fold((f64::MAX, f64::MIN), |a, v| (a.0.min(*v), a.1.max(*v)));
    assert!(hi - lo > 1000.0, "cavity pressure swing {} Pa: the resonator did not ring", hi - lo);
    1.0 / period(&r.time, &pc, 0.0)
}

#[test]
fn helmholtz_frequency_with_and_without_neck_end_corrections() {
    let mech = omp::gas::thermo::load("gri30.yaml", "").unwrap();
    let c = mech.mix(&mech.y_of_x("O2:1, N2:3.76").unwrap()).sound(300.0);
    let a = std::f64::consts::PI * 0.25 * NECK_D * NECK_D;
    let r_neck = 0.5 * NECK_D;
    let f_th = |l_eff: f64| c / (2.0 * std::f64::consts::PI) * (a / l_eff * (1.0 / V + 1.0 / V_R)).sqrt();
    let l_on = NECK_L + (0.85 + 0.61) * r_neck;
    let (f_on, f_off) = (ring_frequency(true), ring_frequency(false));
    assert!(rel(f_on, f_th(l_on)) < 0.02, "with end corrections: {f_on} Hz vs {} Hz (L_eff = {l_on} m)", f_th(l_on));
    assert!(
        rel(f_off, f_th(NECK_L)) < 0.02,
        "without end corrections: {f_off} Hz vs {} Hz (L_eff = {NECK_L} m)",
        f_th(NECK_L)
    );
    let ratio = f_off / f_on;
    let ratio_ref = (l_on / NECK_L).sqrt();
    assert!(rel(ratio, ratio_ref) < 0.015, "f_off/f_on = {ratio} vs √(L_eff/L) = {ratio_ref}");
}
