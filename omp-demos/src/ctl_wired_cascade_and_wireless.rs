#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Closed-loop thermal plant regulated by a wired E2 signal chain and wireless signal bus:
/// `ctl_sensor` -> `ctl_filter` (1st-order LP, τ = 2 s) -> `ctl_pid_gs` (temperature-scheduled PID)
/// -> `ctl_rate_limit` (±150 W/s) -> `ctl_saturate` ([0, 1200] W, smooth knee 50 W)
/// -> `ctl_wireless_tx` (`tag = "heater_cmd"`) => `ctl_wireless_rx` -> `ctl_actuator` (`Heater | P`).
///
/// Analytic check (thermal plant C = 500 J/K, G = 10 W/K, T_amb = 300 K, T_sp = 350 K):
/// - Steady-state temperature: T_ss = T_sp = 350.0 K (76.85 °C).
/// - Steady-state heater power: P_ss = G * (T_sp - T_amb) = 10 * (350 - 300) = 500.0 W (within < 1%).
/// - Wireless bus identity: CmdRx | out == CmdTx | tx at every sample (zero-step topological latency).
pub fn build() -> Project {
    let mut b = B::new(
        "Wired control cascade and wireless bus - gain-scheduled thermal regulation",
        "Closed-loop temperature regulation of a lumped thermal mass using the wired E2 control-block palette and a named wireless signal bus. \
         A 500 J/K thermal mass (Plant, initial temperature 300 K) loses heat through a 10 W/K conductance (Loss) to 300 K ambient air (Ambient) and is heated by a controlled Heat Flow Source (Heater). \
         The wired signal chain reads Plant | temperature with a Signal Sensor (TempSensor), filters it through a 1st-order low-pass filter (MeasFilter, τ = 2 s), and feeds a Gain-Scheduled PID controller (GainPid) whose gains interpolate smoothly with temperature (K_p: 40 -> 20 W/K, K_i: 1.5 -> 0.8 W/(K·s), K_d: 10 -> 5 W·s/K over 300–380 K) against a 350 K Setpoint. \
         The PID command passes through a Rate Limiter (RateLimit, ±150 W/s) and a smooth-knee Saturation block (Sat, [0, 1200] W, knee 50 W), then hops over the wireless signal bus tag 'heater_cmd' (CmdTx -> CmdRx) to a Signal Actuator (HeaterAct) driving Heater | P. \
         Analytic check: in steady state the integral action holds Plant | temperature = T_sp = 350.0 K (76.85 °C) and the energy balance requires Heater | P = G·(T_sp − T_amb) = 10 × (350 − 300) = 500.0 W (within < 1%; linear core of Sat is [50, 1150] W so Sat is unity at 500 W). Near 350 K the closed-loop poles have damping ratio ζ ≈ 0.79 and decay time ≈ 29 s, settling well before t = 250 s. Because the signal graph is acyclic, Kahn topological evaluation executes CmdTx before CmdRx within the same step so CmdRx | out == CmdTx | tx identically.",
    );
    b.note(
        60.0,
        20.0,
        "Wired E2 control chain (top lane) regulates the lumped thermal plant (bottom lane). The command crosses the wireless bus tag 'heater_cmd' (CmdTx -> CmdRx) with zero-step topological latency.",
    );

    // ------------------------------------------------------------------ control lane (wired + wireless)
    let sp = b.add("ctl_gain", "Setpoint", 80.0, 80.0, &[("gain", n(0.0)), ("bias", n(350.0))]);
    let sensor = b.add(
        "ctl_sensor",
        "TempSensor",
        80.0,
        200.0,
        &[
            ("meas", txt("Plant | temperature")),
            ("scale", n(1.0)),
            ("offset", n(0.0)),
            ("default_val", n(300.0)),
        ],
    );
    let filt = b.add(
        "ctl_filter",
        "MeasFilter",
        240.0,
        200.0,
        &[
            ("filter_type", ch("1st-order LP")),
            ("tau", n(2.0)),
            ("gain", n(1.0)),
            ("y0", n(300.0)),
        ],
    );
    let pid = b.add(
        "ctl_pid_gs",
        "GainPid",
        420.0,
        140.0,
        &[
            ("sched_pts", txt("300, 330, 350, 380")),
            ("kp_pts", txt("40, 35, 25, 20")),
            ("ki_pts", txt("1.5, 1.2, 1.0, 0.8")),
            ("kd_pts", txt("10, 8, 5, 5")),
            ("kd_tau", n(2.0)),
            ("bias", n(0.0)),
            ("u_min", n(0.0)),
            ("u_max", n(1200.0)),
            ("antiwindup", yes()),
        ],
    );
    let rate = b.add(
        "ctl_rate_limit",
        "RateLimit",
        600.0,
        140.0,
        &[
            ("du_pos", n(150.0)),
            ("du_neg", n(-150.0)),
            ("y0", n(0.0)),
            ("init_from_input", no()),
        ],
    );
    let sat = b.add(
        "ctl_saturate",
        "Sat",
        760.0,
        140.0,
        &[("u_min", n(0.0)), ("u_max", n(1200.0)), ("knee", n(50.0))],
    );
    let tx = b.add("ctl_wireless_tx", "CmdTx", 920.0, 140.0, &[("tag", txt("heater_cmd"))]);
    let rx = b.add(
        "ctl_wireless_rx",
        "CmdRx",
        1080.0,
        140.0,
        &[("tag", txt("heater_cmd")), ("default_val", n(0.0))],
    );
    let act = b.add(
        "ctl_actuator",
        "HeaterAct",
        1240.0,
        140.0,
        &[
            ("target", txt("Heater | P")),
            ("scale", n(1.0)),
            ("offset", n(0.0)),
            ("u_min", n(0.0)),
            ("u_max", n(1200.0)),
        ],
    );

    b.con(sensor, "out", filt, "in");
    b.con(sp, "out", pid, "sp");
    b.con(filt, "out", pid, "meas");
    b.con(filt, "out", pid, "sched");
    b.con(pid, "out", rate, "in");
    b.con(rate, "out", sat, "in");
    b.con(sat, "out", tx, "in");
    b.con(rx, "out", act, "in");

    // ------------------------------------------------------------------ heat lane (lumped thermal plant)
    let t_amb = 300.0;
    let heater = b.add("th_heat_source", "Heater", 240.0, 360.0, &[("P", f(FnSpec::Const { v: 0.0 }))]);
    let plant = b.add(
        "th_mass",
        "Plant",
        460.0,
        360.0,
        &[("mode", ch("Heat capacity")), ("c", n(500.0)), ("T0", n(t_amb))],
    );
    let loss = b.add(
        "th_conduction",
        "Loss",
        680.0,
        360.0,
        &[("mode", ch("Thermal conductance")), ("g", n(10.0))],
    );
    let ambient = b.add("th_temperature", "Ambient", 900.0, 360.0, &[("T", f(FnSpec::Const { v: t_amb }))]);

    b.con(heater, "node", plant, "node");
    b.con(loss, "a", plant, "node");
    b.con(loss, "b", ambient, "node");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 250.0;
    s.dt = 0.25;
    s.out_dt = 1.0;
    s.gravity = [0.0; 3];
    b.p
}
