#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// A cold-gas thruster: a nitrogen tank blowing down through a conical nozzle whose mount interface sits on a free body.
/// Impulse check: the body of mass m is pushed along the thrust direction with m·v(t) = ∫ F dt, F being the nozzle
/// thrust (momentum flux plus pressure thrust). The nozzle starts from ambient pressure and the tank drains
/// from 6 bar, so the thrust peaks at about 40 N and falls to 2.5 N after 0.12 s; the velocity ends at about 0.158 m/s
/// for a 10 kg body.
pub fn build() -> Project {
    let mut b = B::new(
        "Cold-gas thruster on a free body - impulse of the nozzle mount",
        "A 2 litre nitrogen tank at 6 bar and 300 K blows down through a quasi-1D conical nozzle (throat radius 5 mm, area ratio 4, 60 cells, frozen composition) into a 1 bar ambient. The nozzle's 'mount' interface carries the thrust vector (direction +x in the body frame) to a free 10 kg body without gravity or joints. \
Check: the momentum of the body equals the time integral of the thrust, m·v(t) = ∫F dt, at every instant (there is no other force on the body); the thrust peaks at about 40 N when the tank is full and decays as the tank empties, and after 0.12 s the body moves at about 0.158 m/s (impulse 1.58 N·s) along +x. Changing the thrust direction to −y moves the body along −y with the same speed.",
    );
    b.add("gas_setup", "GasSetup", 0.0, 0.0, &[("T_amb", n(300.0))]);
    let tank = b.add(
        "gas_volume",
        "Tank",
        40.0,
        140.0,
        &[("v", n(2e-3)), ("p0", n(6e5)), ("T0", n(300.0)), ("comp", ch("Mole fractions")), ("x", txt("N2:1"))],
    );
    let noz = b.add(
        "gas_rocket_nozzle",
        "Nozzle",
        260.0,
        140.0,
        &[
            ("shape", ch("Conical")),
            ("r_t", n(0.005)),
            ("eps", n(4.0)),
            ("cr", n(4.0)),
            ("chem", ch("Frozen (chamber composition)")),
            ("ncells", i(60)),
            ("p0", n(101325.0)),
            ("T0", n(300.0)),
            ("comp", ch("Mole fractions")),
            ("x", txt("N2:1")),
            ("steady", no()),
            ("kinetic", no()),
            ("dir", v3(1.0, 0.0, 0.0)),
        ],
    );
    let amb = b.add("gas_ambient", "Ambient", 480.0, 140.0, &[]);
    let veh = b.add("body", "Vehicle", 260.0, 0.0, &[("mass_mode", ch("Given mass and inertia")), ("mass", n(10.0)), ("inertia", v3(0.1, 0.1, 0.1))]);
    b.set_geom(veh, box_asset("Vehicle", [0.0; 3], [0.3, 0.2, 0.2], [0.0; 3]));
    b.con(tank, "a", noz, "in");
    b.con(noz, "out", amb, "node");
    b.con(noz, "mount", veh, "frame");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.12;
    s.dt = 2e-4;
    s.out_dt = 1e-3;
    b.p
}
