#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, ChoiceCaseParam, FnSpec, Project, StudyKind, Value};

/// Two analytic benches of the control signal graph.
/// Filters: a 50 Hz unit sine (Math block, custom expression) passes through six Tustin-discretized filters tuned to 50 Hz: 1st-order high-pass
/// (tau = 1 / (2 pi 50)), Butterworth low-pass and high-pass (2nd order, fc = 50 Hz), band-pass and notch (fc = 50 Hz, Q = 5) and a lead-lag
/// (tau1 = 5 ms, tau2 = 1 ms). Steady-state gains at 50 Hz: 1/sqrt(2) = 0.7071 for the three corner-frequency filters, 1 for the band-pass, 0 for the
/// notch and sqrt(1 + (w tau1)^2) / sqrt(1 + (w tau2)^2) = 1.776 for the lead-lag.
/// Transforms: a balanced 100 V peak three-phase set is rotated into dq0 with the amplitude-invariant and the power-invariant Clarke-Park block, and
/// the power-invariant dq0 is rotated back (dq0 -> abc). With the angle theta = w t the q axis carries the amplitude: (0, -100, 0) and
/// (0, -100 sqrt(3/2), 0) = (0, -122.47, 0); the round trip reproduces the phases (error 0) and Hypot(d, q) = 122.47.
pub fn build() -> Project {
    let mut b = B::new(
        "Signal filter types at 50 Hz and Clarke-Park round trip (amplitude- and power-invariant)",
        "Two analytic benches of the wired control-signal palette. (1) Filter bank: a unit 50 Hz sine (Signal Math block, custom expression) feeds six Tustin-discretized Signal Filters all tuned to 50 Hz: a 1st-order high-pass (τ = 1/(2π·50)), 2nd-order Butterworth low-pass and high-pass (f_c = 50 Hz), a 2nd-order band-pass and a notch (f_c = 50 Hz, Q = 5) and a lead-lag K(1 + τ1·s)/(1 + τ2·s) with τ1 = 5 ms, τ2 = 1 ms. Expected steady-state amplitudes at 50 Hz (after the 0.3 s settling of the Q = 5 filters): 1/√2 = 0.7071 for the 1st-order high-pass and the two Butterworth filters (the −3 dB point), 1.0 for the band-pass, ≈ 0 (below 1e-3) for the notch, and √(1 + (ωτ1)²)/√(1 + (ωτ2)²) = 1.862/1.048 = 1.776 for the lead-lag (ω = 100π rad/s). (2) Clarke-Park transforms: a balanced three-phase set of 100 V peak (three Signal Math blocks, phases 0°, −120°, +120°) and the angle θ = 2π·50·t are rotated into dq0 by an amplitude-invariant block (ParkAmp) and a power-invariant block (ParkPow), and the power-invariant dq0 is rotated back to abc by a block in dq0 -> abc mode (InvPow), compared with the original phases by three Signal Sums. Analytic check: for a sine reference the q axis carries the amplitude, so ParkAmp gives (d, q, 0) = (0, −100, 0) V and ParkPow gives (0, −100·√(3/2), 0) = (0, −122.47, 0) V; the power-invariant scaling preserves instantaneous power (v_d² + v_q² = (3/2)·V²), Hypot(d, q) of the Signal Math block VmagPow equals 122.47 V, and the round trip ErrA, ErrB, ErrC (original minus rebuilt phase) is zero to rounding.",
    );
    let sine50 = b.add("ctl_math", "Sine50", 60.0, 200.0, &[("op", ch("CustomExpr")), ("expr", txt("sin(2*pi*50*t)"))]);
    let hp1 = b.add("ctl_filter", "HP1", 300.0, 60.0, &[("filter_type", ch("1st-order HP")), ("gain", n(1.0)), ("y0", n(0.0)), ("tau", n(0.0031830988618379067))]);
    let lp2 = b.add("ctl_filter", "LP2", 300.0, 160.0, &[("filter_type", ch("Butterworth LP 2nd")), ("gain", n(1.0)), ("y0", n(0.0)), ("fc", n(50.0))]);
    let hp2 = b.add("ctl_filter", "HP2", 300.0, 260.0, &[("filter_type", ch("Butterworth HP 2nd")), ("gain", n(1.0)), ("y0", n(0.0)), ("fc", n(50.0))]);
    let bp2 = b.add("ctl_filter", "BP2", 300.0, 360.0, &[("filter_type", ch("Bandpass 2nd")), ("gain", n(1.0)), ("y0", n(0.0)), ("fc", n(50.0)), ("q", n(5.0))]);
    let notch = b.add("ctl_filter", "Notch", 300.0, 460.0, &[("filter_type", ch("Notch 2nd")), ("gain", n(1.0)), ("y0", n(0.0)), ("fc", n(50.0)), ("q", n(5.0))]);
    let lead = b.add("ctl_filter", "Lead", 300.0, 560.0, &[("filter_type", ch("Lead-Lag")), ("gain", n(1.0)), ("y0", n(0.0)), ("tau1", n(0.005)), ("tau2", n(0.001))]);
    let va = b.add("ctl_math", "Va", 60.0, 700.0, &[("op", ch("CustomExpr")), ("expr", txt("100*sin(2*pi*50*t)"))]);
    let vb = b.add("ctl_math", "Vb", 60.0, 800.0, &[("op", ch("CustomExpr")), ("expr", txt("100*sin(2*pi*50*t-2*pi/3)"))]);
    let vc = b.add("ctl_math", "Vc", 60.0, 900.0, &[("op", ch("CustomExpr")), ("expr", txt("100*sin(2*pi*50*t+2*pi/3)"))]);
    let theta = b.add("ctl_math", "Theta", 60.0, 1000.0, &[("op", ch("CustomExpr")), ("expr", txt("2*pi*50*t"))]);
    let parkamp = b.add("ctl_dq0", "ParkAmp", 300.0, 760.0, &[("mode", ch("abc -> dq0")), ("scaling", ch("Amplitude-invariant"))]);
    let parkpow = b.add("ctl_dq0", "ParkPow", 300.0, 900.0, &[("mode", ch("abc -> dq0")), ("scaling", ch("Power-invariant"))]);
    let invpow = b.add("ctl_dq0", "InvPow", 560.0, 900.0, &[("mode", ch("dq0 -> abc")), ("scaling", ch("Power-invariant"))]);
    let erra = b.add("ctl_sum", "ErrA", 780.0, 760.0, &[("s1", n(1.0)), ("s2", n(-1.0)), ("s3", n(0.0)), ("bias", n(0.0))]);
    let errb = b.add("ctl_sum", "ErrB", 780.0, 860.0, &[("s1", n(1.0)), ("s2", n(-1.0)), ("s3", n(0.0)), ("bias", n(0.0))]);
    let errc = b.add("ctl_sum", "ErrC", 780.0, 960.0, &[("s1", n(1.0)), ("s2", n(-1.0)), ("s3", n(0.0)), ("bias", n(0.0))]);
    let vmagpow = b.add("ctl_math", "VmagPow", 560.0, 760.0, &[("op", ch("Hypot"))]);
    b.con(sine50, "out", hp1, "in");
    b.con(sine50, "out", lp2, "in");
    b.con(sine50, "out", hp2, "in");
    b.con(sine50, "out", bp2, "in");
    b.con(sine50, "out", notch, "in");
    b.con(sine50, "out", lead, "in");
    b.con(va, "out", parkamp, "in1");
    b.con(vb, "out", parkamp, "in2");
    b.con(vc, "out", parkamp, "in3");
    b.con(theta, "out", parkamp, "theta");
    b.con(va, "out", parkpow, "in1");
    b.con(vb, "out", parkpow, "in2");
    b.con(vc, "out", parkpow, "in3");
    b.con(theta, "out", parkpow, "theta");
    b.con(parkpow, "out1", invpow, "in1");
    b.con(parkpow, "out2", invpow, "in2");
    b.con(parkpow, "out3", invpow, "in3");
    b.con(theta, "out", invpow, "theta");
    b.con(va, "out", erra, "in1");
    b.con(invpow, "out1", erra, "in2");
    b.con(vb, "out", errb, "in1");
    b.con(invpow, "out2", errb, "in2");
    b.con(vc, "out", errc, "in1");
    b.con(invpow, "out3", errc, "in2");
    b.con(parkpow, "out1", vmagpow, "in1");
    b.con(parkpow, "out2", vmagpow, "in2");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.5;
    s.dt = 0.0001;
    s.out_dt = 0.0001;
    b.p
}
