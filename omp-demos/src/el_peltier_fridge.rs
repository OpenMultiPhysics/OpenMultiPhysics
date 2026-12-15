#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Portable thermoelectric fridge (TEC1-12706 class module) with PID voltage control, and a thermoelectric
/// generator on a hot exhaust pipe driving a matched load.
pub fn build() -> Project {
    let mut b = B::new("Thermoelectric fridge with PID control, and an exhaust heat generator",
        "Two thermoelectric applications with the same 40 × 40 mm, 127-couple module (TEC1-12706 class datasheet: I_max = 6 A, V_max = 15.4 V, ΔT_max = 68 K at T_h = 300 K, giving α = 51 mV/K, R = 1.99 Ω, K = 0.52 W/K). Portable fridge: the module's cold side cools a cold plate whose inner fan (5 W/K) cools the cabinet (6 kJ/K: air and drinks, insulation 0.6 W/K to 30 °C ambient); its hot side sits on a fan-cooled heat sink (6 W/K). A PID controller (reverse action, K_p = 4 V/K, K_i = 0.01 V/(K·s), 0–12 V) sets the supply voltage to hold the cabinet at 5 °C: at full 12 V the module draws up to 6.0 A (72 W) while pulling the cabinet down from 30 °C, it undershoots to 4.6 °C and settles at 5.0 °C with 7.6 V, 2.95 A, 22 W electrical, Q_c = 15 W pumped (COP 0.67) and the heat sink at 36 °C. Generator: a second module between an exhaust pipe at 250 °C (0.5 K/W contact) and engine coolant at 90 °C (0.3 K/W) on a matched 2 Ω load: ΔT across the module 97 K, 2.49 V, 3.1 W delivered at 3.9 % efficiency while 80 W pass through it. Thermal masses take T0 and report temperatures in kelvin (set-point 5 °C = 278.15 K, ambient 30 °C = 303.15 K). Look at Cabinet | temperature (K; 278.15 K = 5 °C), the PID output and TEC | COP, cooling power Q_c, and TEG | generated power and generator efficiency.",);
    let amb = 303.15;
    // ------------------------------------------------------------------ cooler
    let sup = b.add("el_vsource", "Supply", 0.0, 0.0, &[("dc", n(12.0))]);
    let tec = b.add("el_peltier", "TEC", 150.0, 0.0, &[]);
    let gnd = b.add("el_ground", "GND", 75.0, 120.0, &[]);
    b.con(sup, "p", tec, "p");
    b.con(tec, "n", gnd, "p");
    b.con(sup, "n", gnd, "p");
    let plate = b.add("th_mass", "ColdPlate", 300.0, -120.0, &[("c", n(150.0)), ("T0", n(amb))]);
    let fan_in = b.add("th_convection", "InnerFan", 450.0, -120.0, &[("h", n(25.0)), ("area", n(0.2))]);
    let cab = b.add("th_mass", "Cabinet", 600.0, -120.0, &[("c", n(6000.0)), ("T0", n(amb))]);
    let ins = b.add("th_conduction", "Insulation", 750.0, -120.0, &[("mode", ch("Thermal conductance")), ("g", n(0.6))]);
    let room = b.add("th_temperature", "Ambient", 900.0, 0.0, &[("T", f(FnSpec::Const { v: amb }))]);
    let sink = b.add("th_mass", "HeatSink", 300.0, 120.0, &[("c", n(300.0)), ("T0", n(amb))]);
    let fan_out = b.add("th_convection", "SinkFan", 450.0, 120.0, &[("h", n(40.0)), ("area", n(0.15))]);
    b.con(tec, "cold", plate, "node");
    b.con(fan_in, "surface", plate, "node");
    b.con(fan_in, "fluid", cab, "node");
    b.con(ins, "a", cab, "node");
    b.con(ins, "b", room, "node");
    b.con(tec, "hot", sink, "node");
    b.con(fan_out, "surface", sink, "node");
    b.con(fan_out, "fluid", room, "node");
    b.add(
        "ctl_pid",
        "Thermostat PID",
        0.0,
        -120.0,
        &[
            ("meas", Value::Text("Cabinet | temperature".into())),
            ("sp", f(FnSpec::Const { v: 278.15 })),
            ("target", Value::Text("Supply | dc".into())),
            ("action", ch(omp_core::control::ACTIONS[1])),
            ("kp", n(4.0)),
            ("ki", n(0.01)),
            ("u_min", n(0.0)),
            ("u_max", n(12.0)),
        ],
    );
    // ------------------------------------------------------------------ generator on an exhaust pipe
    let teg = b.add("el_peltier", "TEG", 150.0, 360.0, &[]);
    let load = b.add("el_resistor", "Load", 0.0, 360.0, &[("r", n(2.0))]);
    let gnd2 = b.add("el_ground", "GND2", 75.0, 480.0, &[]);
    b.con(teg, "p", load, "p");
    b.con(load, "n", gnd2, "p");
    b.con(teg, "n", gnd2, "p");
    let hot_face = b.add("th_mass", "HotFace", 300.0, 240.0, &[("c", n(50.0)), ("T0", n(amb))]);
    let exh_hx = b.add("th_conduction", "ExhaustContact", 450.0, 240.0, &[("r", n(0.5))]);
    let exhaust = b.add("th_temperature", "Exhaust", 600.0, 240.0, &[("T", f(FnSpec::Const { v: 523.15 }))]);
    let cold_face = b.add("th_mass", "ColdFace", 300.0, 480.0, &[("c", n(50.0)), ("T0", n(amb))]);
    let cool_hx = b.add("th_conduction", "CoolantContact", 450.0, 480.0, &[("r", n(0.3))]);
    let coolant = b.add("th_temperature", "EngineCoolant", 600.0, 480.0, &[("T", f(FnSpec::Const { v: 363.15 }))]);
    b.con(teg, "hot", hot_face, "node");
    b.con(exh_hx, "a", hot_face, "node");
    b.con(exh_hx, "b", exhaust, "node");
    b.con(teg, "cold", cold_face, "node");
    b.con(cool_hx, "a", cold_face, "node");
    b.con(cool_hx, "b", coolant, "node");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 14400.0;
    s.dt = 0.5;
    s.out_dt = 10.0;
    b.p
}
