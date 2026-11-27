#![allow(unused_imports)]
use super::*;
use crate::model::{FnSpec, Project, StudyKind, Value};

/// EV battery module (12s4p of 5 A·h 21700 cells) under a repeated urban/highway drive-cycle current, with a
/// liquid cold plate, a coolant loop and a radiator; a PID controller sets the pump speed from the module temperature.
pub fn build() -> Project {
    let mut b = B::new(
        "EV battery module: drive-cycle heating and PID-controlled liquid cooling",
        "Electric-vehicle battery thermal management. A module of 48 cylindrical 21700 cells (12s4p, 5 A·h each: 20 A·h, ≈ 44 V) is an equivalent-circuit battery (generic NMC OCV table, R0 = 18 mΩ and two RC pairs, τ1 = 30 s and τ2 = 320 s, per cell) driven by a drive-cycle current: a 150 s pattern of accelerations (up to 99 A), cruising and regenerative braking (down to −44 A) repeated 12 times. Its heat (I²·R0 plus the RC dissipation) warms the module mass (48 × 70 g × 1000 J/(kg·K) = 3.36 kJ/K), which a liquid cold plate (0.02 K/W) cools into a water–glycol loop: plate coolant → return hose → radiator coolant → pump (10 L/min at full speed, 15 W of pump heat) → plate. The radiator rejects heat to 30 °C air (h·A = 200 W/K). A PID controller (reverse action, K_p = 0.3 /K, K_i = 0.003 /(K·s)) sets the pump speed between 10 % and 100 % to hold the module at 35 °C. Results of the 30 min run: SOC 90 % → 27 %, 12.6 A·h and 0.50 kW·h delivered, 156 W of heat on average (589 W peak); the module warms from 25 °C, overshoots to 36.2 °C and is then held at 35 °C, with the pump settling near 3.4 L/min while the radiator rejects 136 W on average. Look at Module | state of charge, terminal voltage and heat generation, ModuleMass | temperature (°C), PumpController | output and Pump | flow rate.",
    );
    // drive-cycle current of the module (discharge positive): accelerations, cruising, regenerative braking, repeated
    let pattern: [[f64; 2]; 17] = [
        [0.0, 0.0], [3.0, 120.0], [20.0, 120.0], [25.0, 40.0], [55.0, 40.0], [58.0, -60.0], [70.0, -60.0], [73.0, 0.0], [80.0, 0.0],
        [83.0, 180.0], [95.0, 180.0], [100.0, 60.0], [130.0, 60.0], [133.0, -80.0], [143.0, -80.0], [146.0, 0.0], [150.0, 0.0],
    ];
    let mut pts = vec![];
    for k in 0..12 {
        for p in pattern.iter().skip(if k == 0 { 0 } else { 1 }) {
            pts.push([p[0] + 150.0 * k as f64, 0.55 * p[1]]);
        }
    }
    let drive = b.add("el_isource", "DriveCycle", 0.0, 0.0, &[("wave", ch("Function")), ("fn", f(FnSpec::Table { pts }))]);
    let module = b.add(
        "el_battery",
        "Module",
        150.0,
        0.0,
        &[("capacity", n(5.0)), ("r0", n(0.018)), ("r1", n(0.012)), ("c1", n(2500.0)), ("r2", n(0.008)), ("c2", n(40000.0)), ("ns", n(12.0)), ("np", n(4.0)), ("soc0", n(90.0))],
    );
    let gnd = b.add("el_ground", "GND", 75.0, 120.0, &[]);
    b.con(drive, "n", module, "p");
    b.con(drive, "p", gnd, "p");
    b.con(module, "n", gnd, "p");
    // thermal: 48 cells × 70 g × 1000 J/(kg·K); cold plate with thermal pad; water–glycol loop and radiator
    let t0 = 298.15;
    let cells = b.add("th_mass", "ModuleMass", 300.0, 0.0, &[("c", n(48.0 * 0.07 * 1000.0)), ("T0", n(t0))]);
    let plate = b.add("th_conduction", "ColdPlate", 450.0, 0.0, &[("r", n(0.02))]);
    let plate_cool = b.add("th_mass", "PlateCoolant", 600.0, 0.0, &[("mode", ch("Mass × specific heat")), ("m", n(0.5)), ("cp", n(3300.0)), ("T0", n(t0))]);
    let pump = b.add("th_flow", "Pump", 600.0, 120.0, &[("q", n(10.0)), ("rho", n(1070.0)), ("cp", n(3300.0)), ("p_heat", n(15.0))]);
    let ret = b.add("th_flow", "ReturnHose", 750.0, -120.0, &[("same_as", Value::Text("Pump".into())), ("rho", n(1070.0)), ("cp", n(3300.0))]);
    let rad_cool = b.add("th_mass", "RadiatorCoolant", 750.0, 0.0, &[("mode", ch("Mass × specific heat")), ("m", n(1.0)), ("cp", n(3300.0)), ("T0", n(t0))]);
    let rad = b.add("th_convection", "Radiator", 900.0, 0.0, &[("h", n(50.0)), ("area", n(4.0)), ("Tf", f(FnSpec::Const { v: 303.15 }))]);
    b.con(module, "heat", cells, "node");
    b.con(plate, "a", cells, "node");
    b.con(plate, "b", plate_cool, "node");
    b.con(pump, "in", rad_cool, "node");
    b.con(pump, "out", plate_cool, "node");
    b.con(ret, "in", plate_cool, "node");
    b.con(ret, "out", rad_cool, "node");
    b.con(rad, "surface", rad_cool, "node");
    b.add(
        "ctl_pid",
        "PumpController",
        450.0,
        120.0,
        &[
            ("meas", Value::Text("ModuleMass | temperature".into())),
            ("sp", f(FnSpec::Const { v: 308.15 })),
            ("target", Value::Text("Pump | speed".into())),
            ("action", ch(crate::control::ACTIONS[1])),
            ("kp", n(0.3)),
            ("ki", n(0.003)),
            ("u_min", n(0.1)),
            ("u_max", n(1.0)),
        ],
    );
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 1800.0;
    s.dt = 0.1;
    s.out_dt = 2.0;
    b.p
}
