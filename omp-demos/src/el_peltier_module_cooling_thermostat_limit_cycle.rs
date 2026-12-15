#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, ChoiceCaseParam, CaseParam, FnSpec, Project, StudyKind, Value};

/// Thermoelectric cooler (module parameters alpha, R, K) switched by a cooling thermostat (closes on rising temperature) around a thermal mass with a constant heat load. Thermoelectric relations (Goldsmid, Introduction to Thermoelectricity, ch. 1): cold-side heat Q_c = alpha I T_c - I^2 R/2 - K (T_h - T_c), terminal voltage V = alpha (T_h - T_c) + R I.
pub fn build() -> Project {
    let mut b = B::new(
        "Thermoelectric module cooling with a closing thermostat - limit cycle",
        concat!(
            "A thermal mass (200 J/K, start 302 K) takes a constant 8 W heat load and leaks 0.5 W/K to a 300 K ambient. A thermoelectric module (module parameters alpha = 0.05 V/K, R = 2 ohm, K = 0.5 W/K, hot side held at 300 K) is fed from an 8 V source through a thermostat that 'Closes on rising temperature' at 304 K and opens at 298 K (hysteresis 6 K), sensing the mass. Result: a cooling limit cycle.
",
            "Analytic check: with the module off the mass relaxes with the parallel conductance G + K = 1 W/K, tau = 200 s, towards 300 + 8 = 308 K, T(t) = 308 - (308 - T0) exp(-t/tau). The contacts first close at 200 ln(6/4) = 81.1 s (simulated 81.5 s on the 0.5 s output grid) and, after each cool-down, reclose after 200 ln(10/4) = 183.3 s (simulated 183.5 s). With the module on, the current is I = (V - alpha (T_h - T_c))/(R + R_on) = 4.08 A at 304 K (simulated 4.078 A), the cooling power Q_c = alpha I T_c - I^2 R/2 - K (T_h - T_c) = 47.3 W (simulated 47.3 W), and integrating C dT/dt = Q_load - G (T - T_amb) - Q_c from 304 K to 298 K gives an on-time of 32.4 s (simulated 32.5 s). The period is 183.3 + 32.4 = 215.6 s (simulated 216 s), with 6 switching operations in 600 s and the temperature staying within 298.0 to 304.0 K.",
        ),
    );
    let supply = b.add(
        "el_vsource",
        "Supply",
        60.0,
        200.0,
        &[
            ("dc", n(8.0)),
        ],
    );
    let cooling_thermostat = b.add(
        "el_thermostat",
        "Cooling thermostat",
        260.0,
        120.0,
        &[
            ("action", ch("Closes on rising temperature (cooling / fan control)")),
            ("T_hi", n(304.0)),
            ("T_lo", n(298.0)),
            ("r_on", n(0.01)),
            ("r_off", n(100000000.0)),
            ("latch", no()),
        ],
    );
    let tec = b.add(
        "el_peltier",
        "TEC",
        460.0,
        200.0,
        &[
            ("spec", ch("Module parameters (α, R, K)")),
            ("alpha", n(0.05)),
            ("r", n(2.0)),
            ("k", n(0.5)),
        ],
    );
    let gnd = b.add(
        "el_ground",
        "GND",
        260.0,
        320.0,
        &[
        ],
    );
    let cold_mass = b.add(
        "th_mass",
        "Cold mass",
        460.0,
        40.0,
        &[
            ("mode", ch("Heat capacity")),
            ("c", n(200.0)),
            ("T0", n(302.0)),
        ],
    );
    let load = b.add(
        "th_heat_source",
        "Load",
        260.0,
        -60.0,
        &[
            ("P", fc(8.0)),
        ],
    );
    let leak = b.add(
        "th_conduction",
        "Leak",
        660.0,
        40.0,
        &[
            ("mode", ch("Thermal conductance")),
            ("g", n(0.5)),
        ],
    );
    let ambient = b.add(
        "th_temperature",
        "Ambient",
        860.0,
        40.0,
        &[
            ("T", fc(300.0)),
        ],
    );
    let hot_side = b.add(
        "th_temperature",
        "Hot side",
        660.0,
        340.0,
        &[
            ("T", fc(300.0)),
        ],
    );
    b.con(supply, "p", cooling_thermostat, "p");
    b.con(cooling_thermostat, "n", tec, "p");
    b.con(tec, "n", gnd, "p");
    b.con(supply, "n", gnd, "p");
    b.con(cooling_thermostat, "heat", cold_mass, "node");
    b.con(tec, "cold", cold_mass, "node");
    b.con(tec, "hot", hot_side, "node");
    b.con(load, "node", cold_mass, "node");
    b.con(leak, "a", cold_mass, "node");
    b.con(leak, "b", ambient, "node");
    let s = &mut b.p.study;
s.kind = StudyKind::Transient;
s.gravity = [0.0, 0.0, 0.0];
s.t_end = 600.0;
s.dt = 0.05;
s.out_dt = 0.5;
    b.p
}
