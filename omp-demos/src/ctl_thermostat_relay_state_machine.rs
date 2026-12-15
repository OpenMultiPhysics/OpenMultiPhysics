#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, ChoiceCaseParam, FnSpec, Project, StudyKind, Value};

/// Heated thermal mass (C = 500 J/K, G = 10 W/K to 300 K ambient, heater 1000 W) under a two-mode controller: a Finite State Machine runs the
/// heater at full power (state warmup) until the temperature reaches 335 K and then hands over (state regulate) to a hysteresis relay (on at
/// T <= 335 K, off at T >= 345 K), the Signal Mux in indexed-select mode picks the active command with the state value.
/// Analytic: tau = C/G = 50 s, T_inf(on) = 400 K. Warm-up time 50 ln(100 / 65) = 21.5 s; on-time 50 ln(65 / 55) = 8.35 s, off-time
/// 50 ln(45 / 35) = 12.57 s, period 20.9 s; mean heater power 1000 * 8.35 / 20.9 = 399 W = G (340 K - 300 K).
pub fn build() -> Project {
    let mut b = B::new(
        "Thermostat limit cycle - hysteresis relay, state machine and indexed signal select",
        "A heated thermal mass (C = 500 J/K) loses heat through a 10 W/K conductance to 300 K ambient and is warmed by a 1000 W heat source, so the time constant is τ = C/G = 50 s and the full-power asymptote is 400 K. A Signal Sensor reads its temperature. A Finite State Machine (Mode, states warmup = 1 and regulate = 2, rule \"warmup -> regulate when u1 >= 335\") supervises the heater: a Signal Sum forms the error 340 K − T for a Hysteresis Relay (Thermostat, on at an error of +5 K, off at −5 K, output 1 / 0 scaled to 1000 W), and a Signal Mux in indexed-select mode takes the state value as its selector to pass either the constant full-power command (state 1) or the relay power (state 2) to the heater through a Signal Actuator. Analytic check (first-order heating and cooling between 335 K and 345 K): warm-up time τ·ln((400 − 300)/(400 − 335)) = 21.5 s (the machine switches at 21.6 s); relay on-time τ·ln((400 − 335)/(400 − 345)) = 8.35 s, off-time τ·ln((345 − 300)/(335 − 300)) = 12.57 s, so the limit cycle has a period of 20.9 s and a duty of 39.9 %. The mean heater power over whole cycles is 1000 W × 8.35/20.92 = 399 W, which equals the loss G·(340 K − 300 K) = 400 W at the mean temperature 340 K (simulated 399.6 W and 339.9 K, temperature swing 335.0 … 345.0 K).",
    );
    let tempsensor = b.add("ctl_sensor", "TempSensor", 60.0, 200.0, &[("meas", txt("Plant | temperature")), ("scale", n(1.0)), ("offset", n(0.0)), ("default_val", n(300.0))]);
    let error = b.add("ctl_sum", "Error", 240.0, 300.0, &[("s1", n(-1.0)), ("s2", n(0.0)), ("s3", n(0.0)), ("bias", n(340.0))]);
    let thermostat = b.add("ctl_relay", "Thermostat", 420.0, 300.0, &[("on_thresh", n(5.0)), ("off_thresh", n(-5.0)), ("v_on", n(1.0)), ("v_off", n(0.0)), ("init_on", yes())]);
    let relaypower = b.add("ctl_gain", "RelayPower", 600.0, 300.0, &[("gain", n(1000.0)), ("bias", n(0.0))]);
    let fullpower = b.add("ctl_gain", "FullPower", 600.0, 160.0, &[("gain", n(0.0)), ("bias", n(1000.0))]);
    let mode = b.add("ctl_state_machine", "Mode", 420.0, 100.0, &[("states", txt("warmup=1; regulate=2")), ("initial_state", txt("warmup")), ("transitions", txt("warmup -> regulate when u1 >= 335.0")), ("min_dwell", n(0.0))]);
    let powerselect = b.add("ctl_mux", "PowerSelect", 780.0, 220.0, &[("mode", ch("Indexed select")), ("n_inputs", n(2.0))]);
    let heateract = b.add("ctl_actuator", "HeaterAct", 960.0, 220.0, &[("target", txt("Heater | P")), ("scale", n(1.0)), ("offset", n(0.0)), ("u_min", n(0.0)), ("u_max", n(1200.0))]);
    let heater = b.add("th_heat_source", "Heater", 240.0, 460.0, &[("P", f(FnSpec::Const { v: 0.0 }))]);
    let plant = b.add("th_mass", "Plant", 460.0, 460.0, &[("mode", ch("Heat capacity")), ("c", n(500.0)), ("T0", n(300.0))]);
    let loss = b.add("th_conduction", "Loss", 680.0, 460.0, &[("mode", ch("Thermal conductance")), ("g", n(10.0))]);
    let ambient = b.add("th_temperature", "Ambient", 900.0, 460.0, &[("T", f(FnSpec::Const { v: 300.0 }))]);
    b.con(tempsensor, "out", error, "in1");
    b.con(tempsensor, "out", mode, "in1");
    b.con(error, "out", thermostat, "in");
    b.con(thermostat, "out", relaypower, "in");
    b.con(fullpower, "out", powerselect, "in1");
    b.con(relaypower, "out", powerselect, "in2");
    b.con(mode, "out", powerselect, "sel");
    b.con(powerselect, "out", heateract, "in");
    b.con(heater, "node", plant, "node");
    b.con(loss, "a", plant, "node");
    b.con(loss, "b", ambient, "node");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 150.0;
    s.dt = 0.05;
    s.out_dt = 0.1;
    b.p
}
