//! Tonal rotor noise of the propeller example (10 × 4.5 in, two blades, 6000 rpm, actuator disk). The rotor's own
//! Gutin channel must equal Gutin's formula evaluated with the thrust and torque the run reports; the blade-element
//! FW-H model (loading + thickness, near field, rigid floor) must stay within 1.5 dB of it at the first blade passing
//! harmonic (independent Python calculation: +0.7 dB free field, +0.9 dB with the floor 1 m below), fall steeply with the harmonic number
//! (tip Mach 0.23) and the static measures must be consistent: propulsive efficiency 0 at J = 0, power loading T/P.
//! Skipped without `omp-lbm` or a compute device.

use crate::common::*;

#[test]
fn rotor_noise_matches_gutin() {
    if !crate::common::require_lbm() {
        return;
    }
    let mut p = demo_id("cfd_propeller");
    let dom = p.components.iter().find(|c| c.kind == "cfd_domain").unwrap().id;
    p.set(dom, "frame_px", i(32));
    p.study.t_end = 0.12;
    let r = run(&p, 0);
    let t = last(&r, "Prop", "thrust");
    let q = last(&r, "Prop", "torque");
    let power = last(&r, "Prop", "power");
    let w = 6000.0 * std::f64::consts::PI / 30.0;
    // Gutin, 1 m, 100° from the thrust axis, loads at 0.8 R
    let g = omp::cfd::acoustic::gutin(2, w, 0.127, t, q, 1.0, 100f64.to_radians(), 343.0, 2);
    let gutin1 = last(&r, "Prop", "SPL BPF1 Gutin (far field, free)");
    assert!(
        (gutin1 - omp::cfd::acoustic::spl(g[0])).abs() < 0.05,
        "Gutin channel {gutin1} dB vs {} dB",
        omp::cfd::acoustic::spl(g[0])
    );
    // Independent evaluation of Gutin's formula in SI form (Gutin 1936; Goldstein, Aeroacoustics 1976): for the loads
    // at r_e = 0.8 R (thrust T, drag torque Q), observer distance s and angle theta from the thrust axis, harmonic
    // mB of a B-bladed rotor: p_rms = mB w / (2 sqrt(2) pi c0 s) |-T cos(theta) + Q c0 / (w r_e^2)| |J_mB(mB w r_e
    // sin(theta) / c0)|, with the Bessel function from its power series (so neither the library's gutin() nor its
    // Bessel routine is used).
    let bessel_series = |n: usize, x: f64| -> f64 {
        let mut term = (x / 2.0).powi(n as i32) / (1..=n).map(|k| k as f64).product::<f64>().max(1.0);
        let mut sum = term;
        for k in 1..60 {
            term *= -(x / 2.0).powi(2) / (k as f64 * (k + n) as f64);
            sum += term;
        }
        sum
    };
    let (re_load, theta) = (0.8 * 0.127, 100f64.to_radians());
    let mb = 2.0; // first blade passing harmonic of a two-blade rotor
    let p_gutin = mb * w / (2.0 * 2f64.sqrt() * std::f64::consts::PI * 343.0 * 1.0)
        * (-t * theta.cos() + q * 343.0 / (w * re_load * re_load)).abs()
        * bessel_series(2, mb * w * re_load * theta.sin() / 343.0).abs();
    let spl_gutin = 20.0 * (p_gutin / 2e-5).log10();
    measure("gutin_channel_vs_independent_formula", gutin1, spl_gutin);
    assert!(
        (gutin1 - spl_gutin).abs() < 0.05,
        "Gutin channel {gutin1} dB vs independent evaluation of the formula {spl_gutin:.3} dB (T = {t:.3} N, Q = {q:.5} N·m)"
    );
    // T = 2.8 N, Q = 0.032 N·m give 57.6 dB
    assert!((55.0..60.0).contains(&gutin1), "Gutin BPF1 {gutin1} dB");
    let bpf1 = last(&r, "Prop", "SPL BPF1");
    let bpf2 = last(&r, "Prop", "SPL BPF2");
    measure("blade_element_vs_gutin_db", bpf1 - gutin1, 0.0);
    // Observed +0.92 dB between the SPL channel of the model and the Gutin value for the same thrust and torque; 1.5 dB.
    assert!((bpf1 - gutin1).abs() < 1.5, "blade element model {bpf1} dB vs Gutin {gutin1} dB");
    assert!(bpf1 - bpf2 > 12.0, "harmonics fall slowly: {bpf1} dB, {bpf2} dB");
    assert!((last(&r, "Prop", "tonal OASPL") - bpf1).abs() < 0.5);
    // static thrust: η = T·V/P = 0 by definition, power loading T/P
    assert!(last(&r, "Prop", "propulsive efficiency").abs() < 1e-3);
    assert_rel_below(last(&r, "Prop", "power loading"), t / power, 1e-6, "power loading vs thrust / power");
}
