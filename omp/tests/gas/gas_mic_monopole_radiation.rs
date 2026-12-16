//! Far-field microphone of the gas network: monopole radiation p(r, t) = ρ0·q̇(t − r/c)/(4π r) (Kinsler et al.,
//! Fundamentals of Acoustics, ch. 6; ×2 for a source on a reflecting ground, where the image source of equal strength
//! adds in phase in the far field) of the volume velocity q leaving the open pipe end.
//!
//! Setup: an Acoustic Source with q(t) = q0·sin(2π f t), q0 = 1 L/s, f = 100 Hz (ka = 2π f·0.025/c = 0.045 for the
//! 50 mm tail pipe, so the pipe end is a compact monopole) drives a 50 mm tail pipe (d = 50 mm, frictionless) that
//! opens into the Ambient; the microphone is wired to the same node. 0.1 s at 0.1 ms steps (ten periods; the steady
//! signal is read after 0.05 s). With q̇ = q0·ω·cos(ω t):
//!   |p| = ρ0·q0·ω/(4π r)   -> 0.1172 Pa at r = 0.5 m, 0.0586 Pa at 1 m (ρ0 = p/(R T) of the ambient: 1.172 kg/m³),
//!   the half space doubles it,
//!   the delay: rising zero crossings of p at t = r/c + (−π/2 + 2π k)/ω (c = 347.9 m/s: 1.44 ms at 0.5 m).
//! Checks (tolerances from the discretisation: the 1 ms-scale table of q is sampled at 0.1 ms, the derivative is a
//! one-sided difference of the output history, so a systematic lag of about one step is expected):
//! * amplitude 1 % of the formula at 0.5 m (observed +0.25 %); the 1/r law (the ratio of the amplitudes at 0.5 and 1 m
//!   is 2) and the half-space factor 2 both to 0.5 %, as common errors cancel in the ratios (observed 0.03 %);
//! * the phase: the delay between the signals at 0.5 m and 1 m equals Δr/c = 1.44 ms within 0.02 ms (the common
//!   numerical lag cancels), and the delay of each signal relative to the retarded cosine is below 0.15 ms
//!   (1.5 steps; observed 0.1 ms).

use crate::common::*;

const F: f64 = 100.0;
const Q0: f64 = 1.0e-3;

fn run_mic(r_mic: f64, half: bool) -> CaseResult {
    let pts: Vec<[f64; 2]> =
        (0..=1000).map(|k| [k as f64 * 1e-4, Q0 * (2.0 * std::f64::consts::PI * F * k as f64 * 1e-4).sin()]).collect();
    let mut b = B::new("monopole microphone", "");
    let src = b.add("gas_source", "Speaker", 0.0, 0.0, &[("q", f(FnSpec::Table { pts }))]);
    let pipe = b.add(
        "gas_pipe",
        "Tail",
        200.0,
        0.0,
        &[("length", n(0.05)), ("d_a", n(0.05)), ("d_b", n(0.05)), ("ncells", i(10)), ("friction", ch("Frictionless"))],
    );
    let amb = b.add("gas_ambient", "Air", 400.0, 0.0, &[]);
    let mic = b.add("gas_mic", "Mic", 400.0, 150.0, &[("r", n(r_mic)), ("half_space", Value::Bool(half))]);
    b.con(src, "node", pipe, "a");
    b.con(pipe, "b", amb, "node");
    b.con(mic, "node", amb, "node");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.1;
    s.dt = 1e-4;
    s.out_dt = 1e-4;
    run(&b.p, 0)
}

/// Peak of |p| after 0.05 s and the rising zero crossings (after 0.04 s).
fn peak_and_crossings(r: &CaseResult) -> (f64, Vec<f64>) {
    let t = &r.time;
    let y = channel(r, "Mic", "sound pressure");
    let pk = y.iter().zip(t).filter(|(_, tt)| **tt > 0.05).fold(0.0f64, |a, (v, _)| a.max(v.abs()));
    let cr = (0..t.len() - 1)
        .filter(|k| t[*k] > 0.04 && y[*k] < 0.0 && y[*k + 1] >= 0.0)
        .map(|k| t[k] + (t[k + 1] - t[k]) * (-y[k]) / (y[k + 1] - y[k]))
        .collect();
    (pk, cr)
}

/// Delay of the crossings after the retarded cosine, folded into one period (s).
fn lag(cr: &[f64], r_mic: f64, c: f64) -> Vec<f64> {
    let w = 2.0 * std::f64::consts::PI * F;
    let per = 1.0 / F;
    cr.iter()
        .map(|tc| (tc - r_mic / c + std::f64::consts::PI / (2.0 * w) + 0.5 * per).rem_euclid(per) - 0.5 * per)
        .collect()
}

#[test]
fn microphone_radiates_a_monopole_with_the_1_over_r_law_ground_image_and_delay() {
    let mech = omp::gas::thermo::load("gri30.yaml", "").unwrap();
    let air = mech.mix(&mech.y_of_x("O2:1, N2:3.76").unwrap());
    let rho0 = 101325.0 / (air.r * 300.0);
    let c = air.sound(300.0);
    let w = 2.0 * std::f64::consts::PI * F;

    let r1 = run_mic(0.5, false);
    let r2 = run_mic(1.0, false);
    let r3 = run_mic(0.5, true);
    let ((p1, c1), (p2, c2), (p3, _)) = (peak_and_crossings(&r1), peak_and_crossings(&r2), peak_and_crossings(&r3));
    // monopole amplitude
    let a1 = rho0 * Q0 * w / (4.0 * std::f64::consts::PI * 0.5);
    assert!(rel(p1, a1) < 0.01, "amplitude at 0.5 m {p1} Pa vs ρ0·q0·ω/(4π r) = {a1} Pa");
    // 1/r law and half space
    assert!(rel(p1 / p2, 2.0) < 5e-3, "amplitude ratio 0.5 m / 1 m = {} vs 2", p1 / p2);
    assert!(rel(p3 / p1, 2.0) < 5e-3, "half-space / free-space amplitude = {} vs 2", p3 / p1);
    // retarded time
    assert!(c1.len() >= 4 && c2.len() >= 4, "crossings: {} and {}", c1.len(), c2.len());
    let (l1, l2) = (lag(&c1, 0.5, c), lag(&c2, 1.0, c));
    for x in l1.iter().chain(&l2) {
        assert!(x.abs() < 1.5e-4, "signal delayed by {x} s against the retarded cosine");
    }
    let dt_meas = (c2[c2.len() - 1] - c1[c1.len() - 1]).rem_euclid(1.0 / F);
    let dt_ref = 0.5 / c;
    assert!((dt_meas - dt_ref).abs() < 2e-5, "delay between 1 m and 0.5 m {dt_meas} s vs Δr/c = {dt_ref} s");
}
