#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// A PI temperature controller written as a sandboxed WebAssembly module (`builtin:pi`, WAT text built into the program)
/// regulating a lumped thermal mass: `ctl_gain` (set-point) and `ctl_sensor` (`Plant | temperature`) -> `ctl_wasm` ->
/// `ctl_actuator` (`Heater | P`).
///
/// Analytic check (C = 1000 J/K, G = 10 W/K, T_amb = 293.15 K, set-point 313.15 K, K_p = 40 W/K, K_i = 4 W/(K·s)). With
/// u = K_p·e + K_i·∫e the closed loop is C·x'' + (K_p + G)·x' + K_i·x = K_i·r (x = T − T_amb, r = 20 K):
/// - σ = (K_p + G)/(2C) = 0.025 1/s, ω_d = √(K_i/C − σ²) = 0.0581 rad/s (ζ = 0.40, overshoot ≈ 33 % of the step);
/// - x(t) = r + e^(−σt)·[−r·cos(ω_d t) + (K_p·r/C − σ·r)/ω_d · sin(ω_d t)];
/// - the integral action removes the error: T → 313.15 K and the heater power settles at G·r = 200 W.
pub fn build() -> Project {
    let mut b = B::new(
        "WASM PI controller - sandboxed user code in the signal graph (analytic check)",
        "A Heat Flow Source (Heater) heats a 1000 J/K thermal mass (Plant, 293.15 K initial) that loses heat through 10 W/K to 293.15 K ambient air (Loss, Ambient). \
         The heater power is set by a PI controller that is not a library block but a user-code module: the Control signal block 'WASM controller' (HeaterPi, ctl_wasm) runs the built-in example module 'builtin:pi', a WebAssembly module written as WAT text, in the sandbox of the wasmi interpreter (no files, network or clock, 1 MiB of memory, a fuel budget per call). \
         Its inputs are the set-point (Setpoint, a constant 313.15 K made by a Signal Gain) and the measured temperature (Sensor, 'Plant | temperature'); its parameters 'kp, ki, u_min, u_max' = 40, 4, 0, 1500 reach the module through omp_init. \
         To write your own module compile Rust or C to wasm32 with the guest SDK in omp/src/usercode/sdk, or write WAT, and give the path in 'User-code module'. \
         Analytic check: with u = K_p·e + K_i·∫e the loop is C·x'' + (K_p + G)·x' + K_i·x = K_i·r, so x(t) = r + exp(−σt)·[−r·cos(ω_d t) + (K_p·r/C − σ·r)/ω_d·sin(ω_d t)] with σ = (K_p + G)/(2C) = 0.025 1/s and ω_d = √(K_i/C − σ²) = 0.0581 rad/s, a 33 % overshoot (the peak is 26.5 K above ambient) of the 20 K step; the integral action removes the error (T → 313.15 K) and the heater settles at G·r = 200 W. \
         The module is the same algorithm as the native gain-scheduled PID block with constant gains, so the result also equals that block's.",
    );
    b.note(
        60.0,
        20.0,
        "Setpoint and Sensor -> HeaterPi (user-code module builtin:pi, WebAssembly sandbox) -> HeaterAct drives the heater of the thermal plant below.",
    );

    // ------------------------------------------------------------------ signal lane
    let t_amb = 293.15;
    let sp = b.add("ctl_gain", "Setpoint", 80.0, 60.0, &[("gain", n(0.0)), ("bias", n(t_amb + 20.0))]);
    let sens = b.add("ctl_sensor", "Sensor", 80.0, 200.0, &[("meas", txt("Plant | temperature")), ("default_val", n(t_amb))]);
    let pi = b.add(
        "ctl_wasm",
        "HeaterPi",
        320.0,
        130.0,
        &[
            ("module", txt("builtin:pi")),
            ("params", txt("40, 4, 0, 1500")),
            ("n_in", n(2.0)),
            ("n_out", n(1.0)),
        ],
    );
    let act = b.add(
        "ctl_actuator",
        "HeaterAct",
        560.0,
        130.0,
        &[("target", txt("Heater | P")), ("scale", n(1.0)), ("offset", n(0.0)), ("u_min", n(0.0)), ("u_max", n(1500.0))],
    );
    b.con(sp, "out", pi, "in1");
    b.con(sens, "out", pi, "in2");
    b.con(pi, "out1", act, "in");

    // ------------------------------------------------------------------ heat lane
    let heater = b.add("th_heat_source", "Heater", 240.0, 380.0, &[("P", f(FnSpec::Const { v: 0.0 }))]);
    let plant = b.add("th_mass", "Plant", 460.0, 380.0, &[("mode", ch("Heat capacity")), ("c", n(1000.0)), ("T0", n(t_amb))]);
    let loss = b.add("th_conduction", "Loss", 680.0, 380.0, &[("mode", ch("Thermal conductance")), ("g", n(10.0))]);
    let ambient = b.add("th_temperature", "Ambient", 900.0, 380.0, &[("T", f(FnSpec::Const { v: t_amb }))]);
    b.con(heater, "node", plant, "node");
    b.con(loss, "a", plant, "node");
    b.con(loss, "b", ambient, "node");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 300.0;
    s.dt = 0.02;
    s.out_dt = 1.0;
    s.gravity = [0.0; 3];
    b.p
}
