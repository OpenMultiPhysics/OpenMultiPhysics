//! Differential-drive mobile robot with PMSM wheel drives.
#![allow(unused_imports)]
use super::*;
use omp_core::model::{ContactMethod, FnSpec, Project, StudyKind, Value};

const R_W: f64 = 0.10; // wheel radius [m]
const TRACK: f64 = 0.40; // distance between the wheels [m]
const GEAR: f64 = 10.0; // motor turns per wheel turn
const M_CHASSIS: f64 = 24.0;
const M_WHEEL: f64 = 1.5;

pub fn build() -> Project {
    let mut b = B::new(
        "Differential-drive robot - PMSM wheel drives",
        "A 27 kg mobile robot (0.2 m wheels, 0.4 m track, two passive casters) is driven by two 48 V permanent-magnet synchronous motors, each under field-oriented speed control behind a 10:1 gearbox whose reaction acts on the chassis, on a rigid floor (smooth contact, μ = 0.8). The wheel-speed commands are the only input: both wheels accelerate to 10 rad/s in 1 s, run straight for 2 s, then the left wheel goes to 8 rad/s and the right one to 12 rad/s for 4 s (a left turn), and both stop at 8 s. Analytic check (rolling without slip): v = r·(ω_R + ω_L)/2 and the yaw rate ψ' = r·(ω_R − ω_L)/b. Straight: 1.0 m/s (0.5 m covered while speeding up, 2.5 m at 3 s; the run gives 0.995 m/s at 1 s and x = 2.495 m at 3 s). Turn: ψ' = 0.1·4/0.4 = 1 rad/s on a circle of radius (b/2)·(ω_R + ω_L)/(ω_R − ω_L) = 1.0 m; integrating the commands gives a final heading of 4.50 rad (257.8°) and the end point (1.77 m, 1.22 m); the run gives 256.5° and (1.79 m, 1.23 m), with the cruise speed on the arc 0.98 m/s (2 % below the ideal, wheel and caster compliance). Peak motor current about 11.5 A (limit 30 A), while speeding up.",
    );
    let (j_ch, j_w) = (M_CHASSIS, M_WHEEL);
    let floor = b.add("floor", "Floor", 60.0, 700.0, &[("friction", n(0.8)), ("young", n(2e7)), ("restitution", n(0.0))]);
    b.set_geom(floor, box_asset("Floor", [0.0, 0.0, -0.1], [20.0, 20.0, 0.2], [0.0; 3]));
    let chassis = b.add("body", "Chassis", 1300.0, 400.0, &[("mass", n(M_CHASSIS)), ("pos", v3(0.0, 0.0, 0.15))]);
    b.set_geom(chassis, box_asset("Chassis", [0.0; 3], [0.55, 0.30, 0.10], [0.0; 3]));
    let vdc = b.add("el_vsource", "Vdc", 60.0, 60.0, &[("dc", n(48.0))]);
    let gnd = b.add("el_ground", "GND", 60.0, 200.0, &[]);
    b.con(vdc, "n", gnd, "p");
    // wheel speed commands [rad/s]: accelerate, straight, left turn, stop
    let cmd = |wl: f64, wr: f64, left: bool| {
        let w = if left { wl } else { wr };
        let pts = [[0.0, 0.0], [1.0, 10.0], [3.0, 10.0], [3.5, w], [7.5, w], [8.0, 0.0], [9.0, 0.0]];
        // to motor rpm
        pts.iter().map(|p| [p[0], p[1] * GEAR * 60.0 / (2.0 * std::f64::consts::PI)]).collect::<Vec<[f64; 2]>>()
    };
    let wheel_geom = b.add_geom(cyl_asset("Wheel", [0.0, -0.02, 0.0], [0.0, 0.02, 0.0], R_W));
    for (side, y, left) in [("Left", TRACK / 2.0, true), ("Right", -TRACK / 2.0, false)] {
        let wheel = b.add(
            "body",
            &format!("{side} Wheel"),
            1000.0,
            if left { 200.0 } else { 600.0 },
            &[
                ("mass", n(M_WHEEL)),
                ("pos", v3(0.0, y, R_W)),
                ("collide", Value::Bool(true)),
                ("friction", n(0.8)),
                ("restitution", n(0.0)),
                ("young", n(2e7)),
            ],
        );
        b.bind_geom(wheel, wheel_geom);
        // inertia the speed loop sees at the motor: chassis share and wheel (slip-free rolling), plus the rotor
        let j_est = ((j_ch / 2.0 + j_w) * R_W * R_W + 0.5 * j_w * R_W * R_W) / (GEAR * GEAR) + 2.5e-4;
        let (x0, y0) = (200.0, if left { 60.0 } else { 460.0 });
        let inv = b.add("el_inverter3", &format!("{side} Inverter"), x0, y0, &[("fsw", n(10e3)), ("vdc_nom", n(48.0))]);
        let foc = b.add(
            "el_foc",
            &format!("{side} FOC"),
            x0,
            y0 + 120.0,
            &[("mode", ch("Speed")), ("ref", f(FnSpec::Table { pts: cmd(8.0, 12.0, left) })), ("alpha_c", n(500.0)), ("alpha_s", n(20.0)), ("j_est", n(j_est)), ("i_max", n(30.0))],
        );
        let pm = b.add("el_pmsm", &format!("{side} Motor"), x0 + 200.0, y0, &[("preset", ch("0.75 kW / 48 V surface-magnet (generic)")), ("housing_axis", v3(0.0, 1.0, 0.0))]);
        let rotor = b.add("shaft", &format!("{side} Rotor"), x0 + 380.0, y0, &[("inertia", n(2.5e-4))]);
        let gear = b.add("gearbox", &format!("{side} Gear"), x0 + 540.0, y0, &[("ratio", n(1.0 / GEAR)), ("dir", v3(0.0, 1.0, 0.0))]);
        let out = b.add("shaft", &format!("{side} Output"), x0 + 700.0, y0, &[("inertia", n(1e-4))]);
        let drive = b.add("shaft_body", &format!("{side} Drive"), x0 + 860.0, y0, &[("axis", v3(0.0, 1.0, 0.0))]);
        let axle = b.add("revolute", &format!("{side} Axle"), x0 + 860.0, y0 + 200.0, &[("pos", v3(0.0, y, R_W)), ("axis", v3(0.0, 1.0, 0.0))]);
        b.con(vdc, "p", inv, "dcp");
        b.con(inv, "dcn", gnd, "p");
        b.con(inv, "a", pm, "a");
        b.con(inv, "b", pm, "b");
        b.con(inv, "c", pm, "c");
        b.con(foc, "meas", pm, "sense");
        b.con(foc, "cmd", inv, "cmd");
        b.con(pm, "shaft", rotor, "shaft");
        b.con(pm, "housing", chassis, "frame");
        b.con(gear, "in", rotor, "shaft");
        b.con(gear, "out", out, "shaft");
        b.con(gear, "housing", chassis, "frame");
        b.con(drive, "shaft", out, "shaft");
        b.con(drive, "body", wheel, "frame");
        b.con(axle, "A", wheel, "frame");
        b.con(axle, "B", chassis, "frame");
    }
    // casters: frictionless spheres welded to the chassis
    let caster_geom = b.add_geom(sphere_asset("Caster", [0.0; 3], 0.05));
    for (name, mount, x, y) in [("Front Caster", "Front Mount", 0.22, 100.0), ("Rear Caster", "Rear Mount", -0.22, 700.0)] {
        let c = b.add("body", name, 1300.0, y, &[("mass", n(0.5)), ("pos", v3(x, 0.0, 0.05)), ("collide", Value::Bool(true)), ("friction", n(0.0)), ("restitution", n(0.0))]);
        b.bind_geom(c, caster_geom);
        let fx = b.add("fixed_joint", mount, 1150.0, y, &[("pos", v3(x, 0.0, 0.05))]);
        b.con(fx, "A", c, "frame");
        b.con(fx, "B", chassis, "frame");
    }
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 9.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    s.gravity = [0.0, 0.0, -9.81];
    // smooth contact: wheels roll without slip, no hopping
    s.contact_method = ContactMethod::Smc;
    b.p
}
