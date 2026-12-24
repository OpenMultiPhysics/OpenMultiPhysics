use crate::prelude::*;
use BoolOpOrMod::{Subtract, Union};

/// Quarter of a car body: a floor plate with ballast slabs around the hollow strut tower, in which the top of the
/// spring sits.
fn sprung_mass_asset() -> GeometryAsset {
    let bx = |z: f64, a: f64, h: f64| GeomOp::Box {
        center: pv3([0.0, 0.0, z]),
        size: pv3([a, a, h]),
        rot_deg: pv3([0.0; 3]),
    };
    let cyl =
        |z0: f64, z1: f64, r: f64| GeomOp::Cylinder { a: pv3([0.0, 0.0, z0]), b: pv3([0.0, 0.0, z1]), radius: pnum(r) };
    cad_csg(
        "SprungMass",
        vec![
            ("Floor plate", Union, bx(-0.065, 0.5, 0.03)),
            ("Ballast slab 1", Union, bx(-0.025, 0.46, 0.05)),
            ("Ballast slab 2", Union, bx(0.028, 0.4, 0.048)),
            ("Strut tower", Union, cyl(-0.08, 0.095, 0.085)),
            ("Spring seat", Subtract, cyl(-0.1, 0.0, 0.055)),
            ("Damper rod nut", Union, cyl(0.09, 0.115, 0.025)),
        ],
    )
}

/// Platen of the road shaker with its actuator rod.
fn road_asset() -> GeometryAsset {
    let plate = GeomOp::Box { center: pv3([0.0; 3]), size: pv3([0.6, 0.6, 0.02]), rot_deg: pv3([0.0; 3]) };
    let rod =
        |z0: f64, z1: f64, r: f64| GeomOp::Cylinder { a: pv3([0.0, 0.0, z0]), b: pv3([0.0, 0.0, z1]), radius: pnum(r) };
    cad_union(
        "Road",
        vec![("Platen", plate), ("Boss", rod(-0.04, -0.005, 0.1)), ("Actuator rod", rod(-0.26, -0.03, 0.045))],
    )
}

pub fn build() -> Project {
    let mut b = B::new(
        "Quarter-car suspension",
        "After demo_MBS_suspension: a 250 kg sprung mass on a spring-damper above a 30 kg wheel carrier, whose tire spring rests on a road plate driven over a 5 cm bump by a Prescribed Motion. The springs are preloaded (rest lengths for the static ride height), so the car sits still until the bump at 1 s lifts the sprung mass by up to 7.6 cm. Checks: the sprung mass (m = 250 kg, k = 25 kN/m, c = 1.5 kN s/m) has omega = sqrt(k / m) = 10 rad/s and zeta = c / (2 sqrt(k m)) = 0.30, a damped period 2 pi / (omega sqrt(1 - zeta^2)) = 0.66 s (run: 0.675 s with the tire in series) and a step overshoot of 5 cm * (1 + exp(-pi zeta / sqrt(1 - zeta^2))) = 6.9 cm (run: 7.6 cm, the road drops again at 1.3 s just as the mass peaks); after the bump it returns to the ride height z = 0.8 m (run: 0.7987 m at 3 s).",
    );
    let gnd = b.add("ground", "Ground", 80.0, 420.0, &[]);
    // the three parts only move vertically; mass and inertia are those of a box, a disc and a plate
    let part = |b: &mut B, name: &str, y: f32, m: f64, inertia: [f64; 3], z: f64| {
        let params = [
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(m)),
            ("inertia", v3(inertia[0], inertia[1], inertia[2])),
            ("pos", v3(0.0, 0.0, z)),
        ];
        b.add("body", name, 420.0, y, &params)
    };
    let body = part(
        &mut b,
        "SprungMass",
        60.0,
        250.0,
        [6.041_666_666_666_667, 6.041_666_666_666_667, 10.416_666_666_666_666],
        0.8,
    );
    b.set_geom(body, sprung_mass_asset());
    let wheel = part(&mut b, "Wheel", 220.0, 30.0, [0.775, 1.35, 0.775], 0.3);
    import_step(&mut b, wheel, "wheel_and_tyre");
    let road = part(&mut b, "Road", 360.0, 10.0, [0.300_333_333_333_333_3, 0.300_333_333_333_333_3, 0.6], -0.01);
    b.set_geom(road, road_asset());
    let susp = b.add(
        "tsda",
        "Suspension",
        600.0,
        140.0,
        &[("pa", v3(0.0, 0.0, 0.8)), ("pb", v3(0.0, 0.0, 0.3)), ("k", n(2.5e4)), ("c", n(1500.0)), ("l0", n(0.598_1))],
    );
    let tire = b.add(
        "tsda",
        "TireSpring",
        600.0,
        300.0,
        &[("pa", v3(0.0, 0.0, 0.3)), ("pb", v3(0.0, 0.0, 0.0)), ("k", n(2e5)), ("c", n(100.0)), ("l0", n(0.313_734))],
    );
    let g1 = b.add("prismatic", "BodyGuide", 240.0, 60.0, &[("pos", v3(0.0, 0.0, 0.8)), ("axis", v3(0.0, 0.0, 1.0))]);
    let g2 = b.add("prismatic", "WheelGuide", 240.0, 220.0, &[("pos", v3(0.0, 0.0, 0.3)), ("axis", v3(0.0, 0.0, 1.0))]);
    let bump = b.add(
        "prescribed_motion",
        "Bump",
        240.0,
        360.0,
        &[(
            "z",
            f(FnSpec::Table { pts: vec![[0.0, 0.0], [1.0, 0.0], [1.05, 0.05], [1.3, 0.05], [1.35, 0.0], [3.0, 0.0]] }),
        )],
    );
    b.con(susp, "A", body, "frame");
    b.con(susp, "B", wheel, "frame");
    b.con(tire, "A", wheel, "frame");
    b.con(tire, "B", road, "frame");
    b.con(g1, "A", body, "frame");
    b.con(g1, "B", gnd, "frame");
    b.con(g2, "A", wheel, "frame");
    b.con(g2, "B", gnd, "frame");
    b.con(bump, "to", road, "frame");
    let s = &mut b.p.study;
    s.t_end = 3.0;
    s.dt = 1e-3;
    s.out_dt = 0.005;
    b.p
}
