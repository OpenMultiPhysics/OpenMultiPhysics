//! PID Controller driving the reference of a drive controller (ctl_pid → el_foc ref): the FOC Controller in
//! torque mode turns its reference into motor torque through the dq current loops, so a P-only speed controller on
//! top of it, T_ref = K_p·(r − ω), acting on a flywheel J with viscous drag b closes the loop
//! J·ω' = T − b·ω, τ_c·T' = T_ref − T with the current-loop time constant τ_c = 1/(2π·α_c).
//! The reference model integrates exactly this sampled-data loop: the PID samples ω at every Run Setup step and
//! holds its output over the step. It reproduces the run to well below 1 % of the final speed; the lag of the
//! torque loop (≈ 0.4 ms) is what the ideal first-order closed form J/(b + K_p) leaves out (≈ 1 %).
//! The final state is exact: ω → K_p·r/(b + K_p), T = b·ω.
//! The set-point r = 5 rad/s asks for a 10 N·m torque step at the start: the current loops are voltage-limited for the
//! first four 100 µs samples and then settle without a tail (anti-windup to the realizable reference), so the
//! sampled-data loop model with the first-order torque lag still holds: a reference model of the complete sampled
//! loop (FOC current loops on the PMSM, PID at every Run Setup step) differs from it by 0.22 % of the final speed
//! at most and from the ideal first-order form by 1.7 %.

use crate::common::*;

#[test]
fn speed_pid_on_the_foc_torque_reference_follows_the_sampled_data_loop() {
    let (j, bd, r, kp, dt) = (0.05, 0.1, 5.0, 2.0, 5e-4);
    let mut p = demo_id("el_pmsm_torque_flywheel");
    let id = |p: &Project, n: &str| p.components.iter().find(|c| c.name == n).unwrap().id;
    let (foc, sh) = (id(&p, "FOC"), id(&p, "Flywheel"));
    // the PID replaces the reference function; viscous drag on the flywheel
    p.set(foc, "ref", f(FnSpec::Const { v: 0.0 }));
    p.set(sh, "inertia", n(j));
    let drag = p.add("torsion_spring", [620.0, 300.0]);
    p.rename(drag, "Drag");
    p.set(drag, "k", n(0.0));
    p.set(drag, "c", n(bd));
    p.connect((drag, "A"), (sh, "shaft"));
    let pid = p.add("ctl_pid", [340.0, -100.0]);
    p.rename(pid, "SpeedPID");
    for (k, v) in [
        ("meas", Value::Text("Flywheel | speed".into())),
        ("sp", f(FnSpec::Const { v: r })),
        ("target", Value::Text("FOC | ref".into())),
        ("kp", n(kp)),
        ("u_min", n(-20.0)),
        ("u_max", n(20.0)),
    ] {
        p.set(pid, k, v);
    }
    p.study.t_end = 0.4;
    p.study.dt = dt;
    p.study.out_dt = 4.0 * dt;
    let res = run(&p, 0);
    let w = channel(&res, "Flywheel", "speed");
    let (w_ss, tau) = (kp * r / (bd + kp), j / (bd + kp));
    // reference model: sampled-data loop with the first-order torque loop (exact torque update per sub-step)
    let tau_c = 1.0 / (2.0 * std::f64::consts::PI * 400.0);
    let (sub, h) = (50, dt / 50.0);
    let (mut om, mut tq) = (0.0, 0.0);
    let mut model = vec![om];
    for _ in 0..(0.4 / dt).round() as usize {
        let t_ref = kp * (r - om);
        for _ in 0..sub {
            tq += (t_ref - tq) * (1.0 - (-h / tau_c).exp());
            om += (tq - bd * om) / j * h;
        }
        model.push(om);
    }
    let (mut worst, mut worst_ideal): (f64, f64) = (0.0, 0.0);
    for (k, t) in res.time.iter().enumerate() {
        worst = worst.max((w[k] - model[(t / dt).round() as usize]).abs());
        worst_ideal = worst_ideal.max((w[k] - w_ss * (1.0 - (-t / tau).exp())).abs());
    }
    assert!(worst < 0.01 * w_ss, "largest deviation from the sampled-data model {worst} rad/s");
    // the ideal first-order closed form (no torque-loop lag, no sampling) is a few percent off at most
    assert!(worst_ideal < 0.04 * w_ss, "largest deviation from the first-order response {worst_ideal} rad/s");
    assert!(
        rel(last(&res, "Flywheel", "speed"), w_ss) < 0.01,
        "speed {} rad/s vs {w_ss}",
        last(&res, "Flywheel", "speed")
    );
    // the motor delivers the torque reference, which balances the drag: T = b·ω
    let te = last(&res, "Motor", "electromagnetic torque");
    assert!(rel(te, bd * w_ss) < 0.02, "torque {te} N·m vs {}", bd * w_ss);
}
