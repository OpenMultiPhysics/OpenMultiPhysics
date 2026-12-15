#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// A spinning Chrono flywheel braked by a DC machine working as a generator into a load resistor.
pub fn build() -> Project {
    let mut b = B::new(
        "DC generator braking a flywheel",
        "Electro-mechanical energy conversion: a Chrono flywheel (J = 2 g·m², 200 rad/s initial speed) drives a permanent-magnet DC machine (R_a = 1 Ω, L_a = 2 mH, k = 0.1 V·s/rad) whose terminals feed a 4 Ω load resistor — eddy-current-like braking. With the small armature time constant the speed decays exponentially, ω = ω₀·e^(−t/τ) with τ = J·(R_a + R_L)/k² = 1 s; the load resistor takes R_L/(R_a + R_L) = 80 % of the initial kinetic energy ½Jω₀² = 40 J (32 J), the armature the rest. Voltmeter and ammeter give the load voltage, current and power.",
    );
    let m = b.add("el_dc_motor", "Generator", 240.0, 120.0, &[("preset", ch("Custom")), ("ra", n(1.0)), ("la", n(2e-3)), ("k", n(0.1))]);
    let am = b.add("el_ammeter", "LoadCurrent", 400.0, 40.0, &[]);
    let rl = b.add("el_resistor", "Rload", 540.0, 120.0, &[("r", n(4.0))]);
    let vm = b.add("el_voltmeter", "LoadVoltage", 540.0, 260.0, &[]);
    let g = b.add("el_ground", "GND", 240.0, 280.0, &[]);
    let sh = b.add("shaft", "Flywheel", 60.0, 120.0, &[("inertia", n(2e-3)), ("speed0", n(200.0))]);
    b.con(m, "p", am, "p");
    b.con(am, "n", rl, "p");
    b.con(rl, "n", g, "p");
    b.con(m, "n", g, "p");
    b.con(vm, "p", rl, "p");
    b.con(vm, "n", g, "p");
    b.con(m, "shaft", sh, "shaft");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 3.0;
    s.dt = 1e-3;
    s.out_dt = 5e-3;
    b.p
}
