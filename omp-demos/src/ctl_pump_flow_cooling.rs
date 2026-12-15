#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Liquid-cooled 2 kW power-electronics cold plate: a PID Controller sets the speed of a Speed Motor that drives the
/// shaft of the coolant pump. Steady state (energy balance of the ring): T_plate = T_amb + Q/UA + Q/(ṁ·c_p) + Q/G,
/// so the set-point 65 °C needs ṁ·c_p = 200 W/K (3.40 L/min, 204 rad/s) at 2 kW; at 0.6 kW the pump idles at its
/// minimum speed and the plate settles at 51.2 °C. Verified numbers are in the description.
pub fn build() -> Project {
    let mut b = B::new(
        "Liquid-cooled power electronics - PID pump speed with a load step",
        "Liquid cooling of a power-electronics module with a variable-speed pump (thermal network, Chrono shaft and PID Controller). A cold plate (3.5 kg of aluminium, 3.15 kJ/K) carries the module loss (Load: 0.6 kW, 2.0 kW from t = 1200 s) and is cooled by a water-glycol loop (ρ = 1070 kg/m³, c_p = 3300 J/(kg·K), i.e. 58.9 W/K per L/min): plate-to-coolant resistance 6 mK/W (G = 167 W/K), a pump (5 L/min at its rated 300 rad/s = 2865 rpm, affinity laws, 20 W shaft power at the rated speed), and a radiator (9 kJ/K, UA = 250 W/K to 35 °C air, fan at constant speed). The pump shaft is driven by a Speed Motor; the PID Controller 'PlatePID' (it has no interfaces: it names the measured channel and the driven input in its attributes) measures the plate temperature and commands that speed (reverse action: more speed lowers the temperature; set-point 65 °C, K_p = 20 rad/s per K, K_i = 0.4 rad/(s·K) i.e. T_i = 50 s, bias 60 rad/s; output limits 60–300 rad/s = 573–2865 rpm, i.e. 20–100 % of the rated speed). \
         Analytic check (steady state of the ring): T_plate = T_amb + Q/UA + Q/(ṁ·c_p) + Q/G, so the plate holds 65 °C when ṁ·c_p = Q/(65 − 35 − Q/UA − Q/G). At Q = 2 kW (Q/UA = 8 K, Q/G = 12 K) the coolant must warm by 10 K: ṁ·c_p = 200 W/K (3.40 L/min), pump speed 203.9 rad/s = 1947 rpm; with the 6.4 W of pump losses that heat the coolant 205.1 rad/s = 1958 rpm (run: 205.08 rad/s, 3.418 L/min), radiator coolant 43.0 °C and channel outlet 53.0 °C (run: 43.03 / 53.00 °C). At Q = 0.6 kW the same set-point would need only 25 W/K (0.42 L/min, 25 rad/s), below the minimum speed: the pump idles at 60 rad/s (1 L/min), the output sits at its lower limit, the plate settles at 51.2 °C (analytic 51.20 °C, run 51.198 °C) and the integral term stays at zero (anti-windup). At t = 1200 s the load steps to 2 kW: the plate warms up, crosses 65 °C at 1248 s, peaks at 67.7 °C (+2.7 K at 1280 s) while the pump spins up from idle, and settles within ±0.25 K 302 s after the step (t ≈ 1500 s). The closed loop linearized at 2 kW has its slowest poles at −0.0135 ± 0.0064j 1/s (decay time 74 s; the slowest open-loop time constant of the loop is 70 s), and settling to ±0.25 K takes about 4 of those time constants (≈ 300 s; run: 302 s). Without anti-windup (clear the option in PlatePID) the integral term winds up to about −7300 rad/s by the end of the idle phase and the plate overshoots to 89 °C at t = 2084 s instead of 67.7 °C. Look at ColdPlate | temperature, PlatePID | output (the pump speed command) and integral term, Pump | flow rate and speed, and the Channels and Radiator temperatures.",
    );
    b.note(80.0, 40.0, "PlatePID measures ColdPlate | temperature and sets PumpMotor | speed (no wires: both are named in its attributes). Heat flows left to right, the coolant returns through the pump.");

    // ------------------------------------------------------------------ heat path: module loss -> cold plate -> coolant channels
    let t_amb = 308.15; // 35 °C
    let plate = b.add("th_mass", "ColdPlate", 250.0, 330.0, &[("mode", ch("Mass × specific heat")), ("m", n(3.5)), ("cp", n(900.0)), ("T0", n(t_amb))]);
    let load = b.add("th_heat_source", "Load", 70.0, 330.0, &[("P", f(FnSpec::Table { pts: vec![[0.0, 600.0], [1200.0, 600.0], [1200.5, 2000.0], [2400.0, 2000.0]] }))]);
    let to_cool = b.add("th_conduction", "PlateToCoolant", 450.0, 330.0, &[("mode", ch("Thermal resistance")), ("r", n(0.006))]);
    // 0.3 L of coolant in the cold plate channels: 0.32 kg · 3300 J/(kg·K)
    let chan = b.add("th_mass", "Channels", 640.0, 330.0, &[("mode", ch("Mass × specific heat")), ("m", n(0.32)), ("cp", n(3300.0)), ("T0", n(t_amb))]);
    b.con(to_cool, "a", plate, "node");
    b.con(to_cool, "b", chan, "node");
    b.con(load, "node", plate, "node");

    // ------------------------------------------------------------------ coolant ring: channels -> return -> radiator -> pump -> channels
    // the pump flow Q = 5 L/min · n / n_rated with n_rated = 300 rad/s
    let pump = b.add("th_pump", "Pump", 820.0, 330.0, &[("q", n(5.0)), ("n_rated", n(300.0 * 30.0 / std::f64::consts::PI)), ("p_rated", n(20.0)), ("heat_frac", n(1.0)), ("rho", n(1070.0)), ("cp", n(3300.0))]);
    let ret = b.add("th_flow", "Return", 820.0, 470.0, &[("same_as", Value::Text("Pump".into())), ("rho", n(1070.0)), ("cp", n(3300.0))]);
    // radiator: aluminium core and 1.5 L of coolant lumped into 9 kJ/K
    let rad = b.add("th_mass", "Radiator", 1010.0, 330.0, &[("mode", ch("Heat capacity")), ("c", n(9000.0)), ("T0", n(t_amb))]);
    let ua = b.add("th_conduction", "RadiatorUA", 1190.0, 330.0, &[("mode", ch("Thermal conductance")), ("g", n(250.0))]);
    let air = b.add("th_temperature", "Ambient", 1360.0, 330.0, &[("T", f(FnSpec::Const { v: t_amb }))]);
    b.con(pump, "in", rad, "node");
    b.con(pump, "out", chan, "node");
    b.con(ret, "in", chan, "node");
    b.con(ret, "out", rad, "node");
    b.con(ua, "a", rad, "node");
    b.con(ua, "b", air, "node");

    // ------------------------------------------------------------------ pump drive: speed motor on the pump shaft
    let motor = b.add("motor_speed", "PumpMotor", 640.0, 180.0, &[("speed", f(FnSpec::Const { v: 60.0 }))]);
    let shaft = b.add("shaft", "PumpShaft", 820.0, 180.0, &[("inertia", n(2e-4))]);
    b.con(motor, "out", shaft, "shaft");
    b.con(pump, "shaft", shaft, "shaft");

    // ------------------------------------------------------------------ controller: plate temperature -> pump speed [rad/s]
    b.add(
        "ctl_pid",
        "PlatePID",
        640.0,
        40.0,
        &[
            ("meas", Value::Text("ColdPlate | temperature".into())),
            ("sp", f(FnSpec::Const { v: 338.15 })),
            ("target", Value::Text("PumpMotor | speed".into())),
            ("action", ch(omp_core::control::ACTIONS[1])),
            ("kp", n(20.0)),
            ("ki", n(0.4)),
            ("bias", n(60.0)),
            ("u_min", n(60.0)),
            ("u_max", n(300.0)),
        ],
    );

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 2400.0;
    s.dt = 0.5;
    s.out_dt = 2.0;
    s.gravity = [0.0; 3];
    b.p
}
