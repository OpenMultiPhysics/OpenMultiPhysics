#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Electric room heater under a bimetal thermostat through a winter day.
pub fn build() -> Project {
    let mut b = B::new("Room heating with a thermostat over a winter day",
        "Building heating: a 2 kW electric heater (26.45 Ω on 230 V) switched by a bimetal room thermostat (contacts open at 21 °C, close again at 20 °C: 1 K differential) heats a room lumped into one heat capacity (0.5 MJ/K: air, furniture and the inner layer of the walls) that loses heat through its envelope (UA = 80 W/K) to a winter-day outdoor temperature (−5 °C at 6 am, +6 °C at 2 pm, table over 24 h). From 18 °C the heater runs until the room reaches 21 °C, then the thermostat cycles it: the room stays between 20 and 21 °C, the run shows 89 switching operations in the day, an average heater power of 1.64 kW (duty ≈ 82 %, with longer off periods in the mild afternoon) and an average envelope loss of 1.63 kW. Look at Room | temperature (°C), Thermostat | contacts closed and Heater | power: over the day the mean heater power equals UA times the mean indoor–outdoor difference.");
    let mains = b.add("el_vsource", "Mains", 0.0, 0.0, &[("dc", n(230.0))]);
    let ts = b.add("el_thermostat", "Thermostat", 150.0, 0.0, &[("T_hi", n(294.15)), ("T_lo", n(293.15))]);
    let heater = b.add("el_resistor", "Heater", 300.0, 0.0, &[("r", n(230.0 * 230.0 / 2000.0)), ("alpha_r", n(0.0))]);
    let gnd = b.add("el_ground", "GND", 150.0, 120.0, &[]);
    b.con(mains, "p", ts, "p");
    b.con(ts, "n", heater, "p");
    b.con(heater, "n", gnd, "p");
    b.con(mains, "n", gnd, "p");
    let room = b.add("th_mass", "Room", 300.0, 240.0, &[("c", n(5.0e5)), ("T0", n(291.15))]);
    let walls = b.add("th_conduction", "Envelope", 450.0, 240.0, &[("mode", ch("Thermal conductance")), ("g", n(80.0))]);
    let day = FnSpec::Table { pts: vec![[0.0, 271.15], [21600.0, 268.15], [50400.0, 279.15], [64800.0, 276.15], [86400.0, 271.15]] };
    let out = b.add("th_temperature", "Outdoor", 600.0, 240.0, &[("T", f(day))]);
    b.con(heater, "heat", room, "node");
    b.con(ts, "heat", room, "node");
    b.con(walls, "a", room, "node");
    b.con(walls, "b", out, "node");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 86400.0;
    s.dt = 5.0;
    s.out_dt = 60.0;
    b.p
}
