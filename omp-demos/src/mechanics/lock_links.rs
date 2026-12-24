use crate::prelude::*;
use BoolOpOrMod::{Subtract, Union};
use std::f64::consts::PI;

fn block(c: [f64; 3], size: [f64; 3]) -> GeomOp {
    GeomOp::Box { center: pv3(c), size: pv3(size), rot_deg: pv3([0.0; 3]) }
}

fn z_cyl(x: f64, y: f64, z0: f64, z1: f64, r: f64) -> GeomOp {
    GeomOp::Cylinder { a: pv3([x, y, z0]), b: pv3([x, y, z1]), radius: pnum(r) }
}

/// Brake disc with hub, bore and a circle of holes.
fn wheel_asset() -> GeometryAsset {
    let mut shapes = vec![
        ("Friction ring", Union, z_cyl(0.0, 0.0, -0.012, 0.012, 0.2)),
        ("Hub", Union, z_cyl(0.0, 0.0, -0.025, 0.025, 0.07)),
    ];
    let names = ["Hole 1", "Hole 2", "Hole 3", "Hole 4", "Hole 5", "Hole 6", "Hole 7", "Hole 8"];
    for (k, name) in names.into_iter().enumerate() {
        let a = k as f64 * PI / 4.0;
        shapes.push((name, Subtract, z_cyl(0.125 * a.cos(), 0.125 * a.sin(), -0.03, 0.03, 0.022)));
    }
    shapes.push(("Bore", Subtract, z_cyl(0.0, 0.0, -0.03, 0.03, 0.028)));
    cad_csg("Wheel", shapes)
}

/// Bearing spindle and the brake caliper around the rim, both on one base plate.
fn brake_stand_asset() -> GeometryAsset {
    cad_union(
        "BrakeStand",
        vec![
            ("Base plate", block([0.06, 0.0, -0.17], [0.42, 0.2, 0.02])),
            ("Bearing housing", z_cyl(0.0, 0.0, -0.165, -0.05, 0.06)),
            ("Spindle", z_cyl(0.0, 0.0, -0.06, 0.035, 0.027)),
            ("Caliper post", block([0.23, 0.0, -0.09], [0.04, 0.07, 0.15])),
            ("Caliper bridge", block([0.22, 0.0, 0.0], [0.025, 0.09, 0.07])),
            ("Upper pad", block([0.19, 0.0, 0.025], [0.05, 0.09, 0.022])),
            ("Lower pad", block([0.19, 0.0, -0.025], [0.05, 0.09, 0.022])),
        ],
    )
}

/// Sled on two skids with the pin that the spline holds.
fn sled_asset() -> GeometryAsset {
    cad_union(
        "Slider",
        vec![
            ("Deck", block([0.0, 0.0, 0.0], [0.11, 0.09, 0.04])),
            ("Left skid", block([0.0, 0.035, -0.035], [0.12, 0.02, 0.05])),
            ("Right skid", block([0.0, -0.035, -0.035], [0.12, 0.02, 0.05])),
            ("Guide pin", z_cyl(0.0, 0.0, 0.0, 0.05, 0.014)),
        ],
    )
}

/// Calibration weight with a lifting eye.
fn weight_asset() -> GeometryAsset {
    let eye = GeomOp::Torus {
        center: pv3([0.0, 0.0, 0.095]),
        axis: pv3([0.0, 1.0, 0.0]),
        major: pnum(0.02),
        minor: pnum(0.006),
    };
    cad_union(
        "Mass",
        vec![
            ("Body", z_cyl(0.0, 0.0, -0.07, 0.045, 0.068)),
            ("Neck", z_cyl(0.0, 0.0, 0.04, 0.078, 0.022)),
            ("Lifting eye", eye),
        ],
    )
}

/// Flat table under the sled and the gantry that holds the actuator above the weight.
fn gantry_asset() -> GeometryAsset {
    cad_union(
        "Gantry",
        vec![
            ("Sled table", block([1.82, 0.0, -0.07], [1.9, 1.05, 0.02])),
            ("Table leg 1", block([0.95, 0.0, -0.13], [0.05, 0.9, 0.1])),
            ("Table leg 2", block([2.69, 0.0, -0.13], [0.05, 0.9, 0.1])),
            ("Actuator barrel", z_cyl(3.5, 0.0, 1.2, 1.45, 0.035)),
            ("Barrel cap", z_cyl(3.5, 0.0, 1.44, 1.47, 0.048)),
            ("Arm", block([3.66, 0.0, 1.48], [0.4, 0.07, 0.04])),
            ("Column", block([3.83, 0.0, 0.66], [0.07, 0.07, 1.68])),
            ("Column foot", block([3.83, 0.0, -0.17], [0.3, 0.3, 0.02])),
        ],
    )
}

pub fn build() -> Project {
    let mut b = B::new(
        "Brake, trajectory and actuator links",
        "Chrono's ChLinkLock family: a spinning wheel on a bearing is stopped by a joint brake (ChLinkLockBrake) engaged at t = 0.5 s, a slider follows a spline track with a prescribed time law (ChLinkLockTrajectory), and a lock linear actuator (ChLinkLockLinActuator) oscillates a hanging mass. The wheel (49.0 kg), slider (1.0 kg) and mass (4.29 kg) are drawn as brake disc, sled and calibration weight with the mass properties of a solid steel disc, a 0.1 m cube and a sphere of radius 0.08 m.",
    );
    // solid disc of radius 0.2 m and width 0.05 m, 7800 kg/m3
    let m_wheel = 7800.0 * PI * 0.2 * 0.2 * 0.05;
    let it = m_wheel * (3.0 * 0.2 * 0.2 + 0.05 * 0.05) / 12.0;
    let wheel = b.add(
        "body",
        "Wheel",
        120.0,
        120.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(m_wheel)),
            ("inertia", v3(it, it, 0.5 * m_wheel * 0.2 * 0.2)),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("angvel", v3(0.0, 0.0, 20.0)),
        ],
    );
    b.set_geom(wheel, wheel_asset());
    let br = b.add(
        "joint_brake",
        "Brake",
        120.0,
        280.0,
        &[
            ("loc_mode", ch("Relative to A")),
            ("tmax", n(30.0)),
            ("modulation", f(FnSpec::Step { t0: 0.5, y0: 0.0, t1: 0.55, y1: 1.0 })),
        ],
    );
    b.con(br, "A", wheel, "frame");
    // the brake only applies a torque: the wheel needs its own bearing (about its spin axis z)
    let bearing =
        b.add("revolute", "WheelBearing", 120.0, 440.0, &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 0.0, 1.0))]);
    b.con(bearing, "A", wheel, "frame");
    let slider = b.add(
        "body",
        "Slider",
        320.0,
        120.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(1.0)),
            ("inertia", v3(0.02 / 12.0, 0.02 / 12.0, 0.02 / 12.0)),
            ("pos", v3(1.0, 0.0, 0.0)),
        ],
    );
    b.set_geom(slider, sled_asset());
    let tr = b.add(
        "trajectory",
        "Track",
        320.0,
        280.0,
        &[
            ("pa", v3(1.0, 0.0, 0.0)),
            ("points", Value::Text("1 0 0; 1.4 0.4 0; 1.8 0 0; 2.2 -0.4 0; 2.6 0 0".into())),
            ("fn", f(FnSpec::Ramp { y0: 0.0, slope: 0.5 })),
        ],
    );
    b.con(tr, "A (follower)", slider, "frame");
    // sphere of radius 0.08 m, 2000 kg/m3
    let m_hung = 2000.0 * 4.0 / 3.0 * PI * 0.08f64.powi(3);
    let i_hung = 0.4 * m_hung * 0.08 * 0.08;
    let mass = b.add(
        "body",
        "Mass",
        520.0,
        120.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(m_hung)),
            ("inertia", v3(i_hung, i_hung, i_hung)),
            ("pos", v3(3.5, 0.0, 0.5)),
        ],
    );
    b.set_geom(mass, weight_asset());
    let act = b.add(
        "lin_actuator",
        "Actuator",
        520.0,
        280.0,
        &[
            ("pt_mode", ch("Absolute")),
            ("pa", v3(3.5, 0.0, 0.5)),
            ("pb", v3(3.5, 0.0, 1.2)),
            ("offset", n(-1.0)),
            ("fn", f(FnSpec::Sine { amp: 0.15, freq: 1.0, phase: 0.0, offset: 0.0 })),
        ],
    );
    b.con(act, "A", mass, "frame");
    let brake_stand = b.add("body", "BrakeStand", 120.0, 600.0, &[("fixed", yes())]);
    b.p.comp_mut(brake_stand).unwrap().material = Some("steel_s355".into());
    b.set_geom(brake_stand, brake_stand_asset());
    let gantry = b.add("body", "Gantry", 520.0, 440.0, &[("fixed", yes())]);
    b.p.comp_mut(gantry).unwrap().material = Some("steel_s355".into());
    b.set_geom(gantry, gantry_asset());
    let s = &mut b.p.study;
    s.t_end = 2.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    s.solver_qr = true;
    b.p
}
