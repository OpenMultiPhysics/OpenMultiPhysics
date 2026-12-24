use crate::prelude::*;
use BoolOpOrMod::{Subtract, Union};

/// Air-bearing test sled: deck on three pads, the gas bottle in two saddles, the valve and the conical nozzle (throat
/// radius 5 mm, exit radius 10 mm) pointing to -x, so that the thrust pushes the sled to +x.
fn sled_asset() -> GeometryAsset {
    let bar = |c: [f64; 3], s: [f64; 3]| GeomOp::Box { center: pv3(c), size: pv3(s), rot_deg: pv3([0.0; 3]) };
    let xcyl = |x0: f64, x1: f64, r: f64| GeomOp::Cylinder { a: pv3([x0, 0.0, 0.0]), b: pv3([x1, 0.0, 0.0]), radius: pnum(r) };
    let pad = |x: f64, y: f64| GeomOp::Cylinder { a: pv3([x, y, -0.1]), b: pv3([x, y, -0.062]), radius: pnum(0.03) };
    let dome = |x: f64| GeomOp::Sphere { center: pv3([x, 0.0, 0.0]), radius: pnum(0.055) };
    let cone = |x0: f64, x1: f64, r0: f64, r1: f64| GeomOp::Cone { a: pv3([x0, 0.0, 0.0]), b: pv3([x1, 0.0, 0.0]), ra: pnum(r0), rb: pnum(r1) };
    cad_csg(
        "Vehicle",
        vec![
            ("Deck", Union, bar([0.0, 0.0, -0.066], [0.3, 0.2, 0.012])),
            ("Pad rear left", Union, pad(-0.11, 0.065)),
            ("Pad rear right", Union, pad(-0.11, -0.065)),
            ("Pad front", Union, pad(0.11, 0.0)),
            ("Saddle rear", Union, bar([-0.035, 0.0, -0.05], [0.02, 0.09, 0.03])),
            ("Saddle front", Union, bar([0.08, 0.0, -0.05], [0.02, 0.09, 0.03])),
            ("Bottle", Union, xcyl(-0.045, 0.095, 0.055)),
            ("Bottle end front", Union, dome(0.095)),
            ("Bottle end rear", Union, dome(-0.045)),
            ("Valve", Union, bar([-0.115, 0.0, 0.0], [0.036, 0.04, 0.04])),
            ("Valve post", Union, bar([-0.115, 0.0, -0.04], [0.016, 0.016, 0.05])),
            ("Valve neck", Union, xcyl(-0.102, -0.095, 0.012)),
            ("Nozzle throat", Union, xcyl(-0.15, -0.13, 0.008)),
            ("Nozzle bell", Union, cone(-0.19, -0.149, 0.012, 0.007)),
            ("Nozzle exit", Subtract, cone(-0.191, -0.155, 0.01, 0.005)),
        ],
    )
}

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
    // the thrust acts through the centre of mass, which stays at the body origin whatever is drawn
    let veh = b.add(
        "body",
        "Vehicle",
        260.0,
        0.0,
        &[("mass_mode", ch("Given mass, COM and inertia")), ("mass", n(10.0)), ("com", v3(0.0, 0.0, 0.0)), ("inertia", v3(0.1, 0.1, 0.1))],
    );
    b.set_geom(veh, sled_asset());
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
