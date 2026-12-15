#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// A heater whose power follows an actuator model imported as an FMU: `ctl_gain` (constant command 1) -> `ctl_fmu`
/// (`builtin:lag1`, τ_a = 20 s, k = 800 W) -> `ctl_actuator` (`Heater | P`) heating a lumped thermal mass.
///
/// Analytic check (C = 500 J/K, G = 10 W/K so τ_p = C/G = 50 s, T_amb = 300 K, P0 = k·1 = 800 W). The FMU output is the
/// exact first-order response P(t) = P0 (1 − exp(−t/τ_a)); the plant then follows
///   T(t) − T_amb = P0/G · [1 − (τ_p·exp(−t/τ_p) − τ_a·exp(−t/τ_a)) / (τ_p − τ_a)].
/// - at t = 100 s: T = 300 + 80·(1 − 0.2211) = 362.3 K;
/// - at t = 300 s: T = 300 + 80·(1 − 0.00413) = 379.67 K, and Heater | P → 800 W.
pub fn build() -> Project {
    let mut b = B::new(
        "FMU actuator lag - imported FMU in the signal graph (analytic check)",
        "A Heat Flow Source (Heater) heats a 500 J/K thermal mass (Plant, 300 K initial) that loses heat through 10 W/K to 300 K ambient air (Loss, Ambient). \
         The heater power is not set directly: a constant command of 1 (Command, a Signal Gain with gain 0 and bias 1) drives a Functional Mock-up Unit (HeaterFmu, Co-Simulation FMU loaded by the pure-Rust FMI loader; here the built-in 'builtin:lag1', y' = (k·u − y)/τ with τ = 20 s and k = 800 W given as start values) \
         and its output goes through a Signal Actuator (HeaterAct) to Heater | P. Replace 'builtin:lag1' by the path of any FMI 2.0 or 3.0 Co-Simulation FMU (for example one exported from this application with `omp-cli export-fmu`) and name its input and output variables in 'Input variables' / 'Output variables'. \
         Analytic check: the FMU advances the first-order lag exactly, P(t) = 800·(1 − exp(−t/20)) W; with the plant time constant τ_p = C/G = 50 s the temperature is T(t) = 300 + (800/10)·[1 − (50·exp(−t/50) − 20·exp(−t/20))/(50 − 20)] K, i.e. 362.3 K at t = 100 s and 379.67 K at t = 300 s with the heater at 800 W. \
         The signal graph samples the FMU once per Run Setup step (0.5 s): the actuator holds the value of the start of each step, so the simulated temperature follows the analytic curve within a few tenths of a kelvin (first-order in the step).",
    );
    b.note(
        60.0,
        20.0,
        "Command -> HeaterFmu (FMU: first-order actuator lag) -> HeaterAct drives the heater of the thermal plant below. The FMU is stepped with the signal graph: one communication step per Run Setup step.",
    );

    // ------------------------------------------------------------------ signal lane
    let cmd = b.add("ctl_gain", "Command", 80.0, 120.0, &[("gain", n(0.0)), ("bias", n(1.0))]);
    let fmu = b.add(
        "ctl_fmu",
        "HeaterFmu",
        300.0,
        120.0,
        &[
            ("fmu", txt("builtin:lag1")),
            ("in_vars", txt("u")),
            ("out_vars", txt("y")),
            ("start_values", txt("tau=20; k=800")),
        ],
    );
    let act = b.add(
        "ctl_actuator",
        "HeaterAct",
        540.0,
        120.0,
        &[
            ("target", txt("Heater | P")),
            ("scale", n(1.0)),
            ("offset", n(0.0)),
            ("u_min", n(0.0)),
            ("u_max", n(1200.0)),
        ],
    );
    b.con(cmd, "out", fmu, "in1");
    b.con(fmu, "out1", act, "in");

    // ------------------------------------------------------------------ heat lane
    let t_amb = 300.0;
    let heater = b.add("th_heat_source", "Heater", 240.0, 340.0, &[("P", f(FnSpec::Const { v: 0.0 }))]);
    let plant = b.add(
        "th_mass",
        "Plant",
        460.0,
        340.0,
        &[("mode", ch("Heat capacity")), ("c", n(500.0)), ("T0", n(t_amb))],
    );
    let loss = b.add(
        "th_conduction",
        "Loss",
        680.0,
        340.0,
        &[("mode", ch("Thermal conductance")), ("g", n(10.0))],
    );
    let ambient = b.add("th_temperature", "Ambient", 900.0, 340.0, &[("T", f(FnSpec::Const { v: t_amb }))]);
    b.con(heater, "node", plant, "node");
    b.con(loss, "a", plant, "node");
    b.con(loss, "b", ambient, "node");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 300.0;
    s.dt = 0.5;
    s.out_dt = 1.0;
    s.gravity = [0.0; 3];
    b.p
}
