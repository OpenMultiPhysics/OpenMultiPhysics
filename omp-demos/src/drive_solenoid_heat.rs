#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// A solenoid held on a 12 V supply with its coil wired to a thermal node: the copper loss heats the coil and its
/// resistance follows the temperature, R(T) = R₀·(1 + α·(T − 25 °C)).
/// Steady state of the node: ΔT·(1 + α·ΔT) = V²·R_th/R₀, ΔT = 58.5 K (C·R_th = 20 s, so 91 % of it after 40 s).
pub fn build() -> Project {
    let mut b = B::new(
        "Solenoid winding heat and resistance rise",
        "A solenoid actuator (4 Ω at 25 °C, copper α = 0.00393 /K) on a 12 V supply pulls its plunger onto the stop within a few milliseconds and is then held, so the supply only feeds the coil: P = V²/R(T) starting at 36 W. The heat interface of the coil is wired to a 10 J/K thermal mass that leaks through 2 K/W into a 25 °C ambient (time constant about 20 s). The copper loss warms the coil, the resistance rises and the current falls. \
Check: after 40 s the coil is at 78.2 °C, its resistance is 4.837 Ω = 4·(1 + 0.00393·53.2) and the loss is V²/R = 29.77 W; the energy fed by the supply, 1262.6 J, equals the heat stored in the node, C·ΔT = 532.4 J, plus the heat passed to the ambient, 730.1 J. The steady state would be ΔT = 58.5 K from ΔT·(1 + α·ΔT) = V²·R_th/R₀.",
    );
    let g = b.add("el_ground", "GND", 60.0, 260.0, &[]);
    let v = b.add("el_vsource", "Supply", 60.0, 120.0, &[("dc", n(12.0))]);
    let sol = b.add("el_solenoid", "Solenoid", 300.0, 120.0, &[("r", n(4.0)), ("alpha_r", n(0.00393))]);
    let coil = b.add("th_mass", "Coil", 300.0, 280.0, &[("c", n(10.0)), ("T0", n(298.15))]);
    let rth = b.add("th_conduction", "Rth", 480.0, 280.0, &[("mode", ch("Thermal resistance")), ("r", n(2.0))]);
    let amb = b.add("th_temperature", "Ambient", 640.0, 280.0, &[("T", fc(298.15))]);
    b.con(v, "p", sol, "p");
    b.con(sol, "n", g, "p");
    b.con(v, "n", g, "p");
    b.con(sol, "heat", coil, "node");
    b.con(coil, "node", rth, "a");
    b.con(rth, "b", amb, "node");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 40.0;
    s.dt = 5e-3;
    s.out_dt = 0.05;
    b.p
}
