#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, ChoiceCaseParam, FnSpec, Project, StudyKind, Value};

/// Unit-step set-point response of a first-order process with dead time, P(s) = exp(-theta s) / (tau s + 1), tau = 1 s, theta = 1 s, built from a
/// State-Space block and a Transport Delay. The PI controller (Kp = 2, Ki = 2, itself a state-space block: A = 0, B = 1, C = Ki, D = Kp) cancels the
/// process pole, so the loop gain is 1/(0.5 s) in the delay-free model. Case 1 (plain PI, feedback y) has gain 2 exp(-s) / s and is unstable
/// (phase crossover at w = pi/2 rad/s with |L| = 4/pi = 1.27). Case 2 (Smith predictor: feedback y + y_m - y_m,delayed from a model copy) recovers
/// the delay-free loop, y(t) = 1 - exp(-(t - theta) / 0.5 s) for t > 1 s: 0.632 at 1.5 s, 0.865 at 2 s, 0.950 at 2.5 s, 0.982 at 3 s.
pub fn build() -> Project {
    let mut b = B::new(
        "Smith predictor for a dead-time process - state-space plant, transport delay and a plain PI loop (cases)",
        "Set-point step on a process with a pure dead time, P(s) = e^(−θs)/(τs + 1) with τ = 1 s and θ = 1 s, built from a State-Space block (Plant) followed by a Transport Delay (PlantDelay). The PI controller (K_p = 2, K_i = 2) is itself a State-Space block (A = 0, B = 1, C = K_i, D = K_p), and the loop is closed through a Signal Sensor that reads the process output of the previous step. A model copy of the process (State-Space ModelFast and Transport Delay ModelDelay, same τ and θ) feeds a Signal Sum FbSmith that forms y + y_m − y_m,delayed, and a Signal Switch (FbSelect, threshold 0.5) selects between the plain output y and that Smith feedback with a case parameter [smith] (Case Setup, 0 = plain PI, 1 = Smith predictor). Analytic check: with K_p = τ/τ_c and K_i = K_p/τ (τ_c = 0.5 s) the PI zero cancels the process pole, so the plain loop has L(s) = 2e^(−s)/s, whose phase crosses −180° at ω = π/2 rad/s with |L| = 4/π = 1.27 > 1: case 1 oscillates with a period of about 4 s and a growing amplitude (the output is 2.5 at 2.5 s, −2.9 at 8 s and 6.6 at 10 s). With the Smith predictor the delay leaves the loop and the closed loop is 1/(τ_c s + 1) delayed by θ: y(t) = 1 − e^(−(t − θ)/τ_c) for t > θ, i.e. 0.632 at 1.5 s, 0.865 at 2.0 s, 0.950 at 2.5 s and 0.982 at 3.0 s (simulated 0.629, 0.863, 0.951, 0.983 with the 2 ms sensor lag), the controller output settles at 1.0. Read the channels \"PlantDelay | out\" and \"PI | out1\".",
    );
    let setpoint = b.add("ctl_gain", "Setpoint", 60.0, 160.0, &[("gain", n(0.0)), ("bias", n(1.0))]);
    let ymeas = b.add("ctl_sensor", "YMeas", 60.0, 320.0, &[("meas", txt("PlantDelay | out")), ("scale", n(1.0)), ("offset", n(0.0)), ("default_val", n(0.0))]);
    let smithon = b.add("ctl_gain", "SmithOn", 60.0, 420.0, &[("gain", n(0.0)), ("bias", Value::Param("smith".into()))]);
    let modelfast = b.add("ctl_state_space", "ModelFast", 560.0, 420.0, &[("a_mat", txt("-1")), ("b_mat", txt("1")), ("c_mat", txt("1")), ("d_mat", txt("0")), ("x0", txt("0"))]);
    let modeldelay = b.add("ctl_delay", "ModelDelay", 720.0, 420.0, &[("tau", n(1.0)), ("y0", n(0.0))]);
    let fbsmith = b.add("ctl_sum", "FbSmith", 720.0, 300.0, &[("s1", n(1.0)), ("s2", n(1.0)), ("s3", n(-1.0))]);
    let fbselect = b.add("ctl_switch", "FbSelect", 560.0, 300.0, &[("thresh", n(0.5)), ("mode", ch(">="))]);
    let error = b.add("ctl_sum", "Error", 260.0, 160.0, &[("s1", n(1.0)), ("s2", n(-1.0))]);
    let pi = b.add("ctl_state_space", "PI", 420.0, 160.0, &[("a_mat", txt("0")), ("b_mat", txt("1")), ("c_mat", txt("2")), ("d_mat", txt("2")), ("x0", txt("0"))]);
    let plant = b.add("ctl_state_space", "Plant", 600.0, 160.0, &[("a_mat", txt("-1")), ("b_mat", txt("1")), ("c_mat", txt("1")), ("d_mat", txt("0")), ("x0", txt("0"))]);
    let plantdelay = b.add("ctl_delay", "PlantDelay", 760.0, 160.0, &[("tau", n(1.0)), ("y0", n(0.0))]);
    b.con(ymeas, "out", fbsmith, "in1");
    b.con(modelfast, "out1", fbsmith, "in2");
    b.con(modeldelay, "out", fbsmith, "in3");
    b.con(ymeas, "out", fbselect, "in_lo");
    b.con(fbsmith, "out", fbselect, "in_hi");
    b.con(smithon, "out", fbselect, "sel");
    b.con(setpoint, "out", error, "in1");
    b.con(fbselect, "out", error, "in2");
    b.con(error, "out", pi, "in1");
    b.con(pi, "out1", plant, "in1");
    b.con(plant, "out1", plantdelay, "in");
    b.con(pi, "out1", modelfast, "in1");
    b.con(modelfast, "out1", modeldelay, "in");
    b.p.cases.cases = vec![
        Case { name: "Plain PI".into(), active: true },
        Case { name: "Smith predictor".into(), active: true },
    ];
    b.p.cases.params = vec![
        CaseParam { name: "smith".into(), unit: "".into(), description: "1 = Smith predictor feedback".into(), values: vec![0.0, 1.0] },
    ];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 10.0;
    s.dt = 0.002;
    s.out_dt = 0.01;
    b.p
}
