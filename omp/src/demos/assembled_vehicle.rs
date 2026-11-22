#![allow(unused_imports)]
use super::*;
use crate::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new(
        "Vehicle assembled from subsystems",
        "A wheeled vehicle built on the model map from Chrono::Vehicle subsystem templates (HMMWV chassis, double-wishbone axles, Pitman-arm steering, 2WD driveline, shafts engine and automatic transmission, TMeasy tires), accelerating and then braking on flat ground. The performance analysis reports acceleration time, stopping distance and ride metrics.",
    );
    let v = b.add("vehicle_custom", "Vehicle", 400.0, 260.0, &[("init_pos", v3(0.0, 0.0, 0.6))]);
    let parts: Vec<(&str, &str, f32, f32, Vec<(&str, Value)>)> = vec![
        ("veh_chassis", "Chassis", 120.0, 80.0, vec![]),
        ("veh_axle", "Front axle", 260.0, 80.0, vec![("index", i(0)), ("suspension", ch("hmmwv/suspension/HMMWV_DoubleWishboneFront.json")), ("location", v3(1.688965, 0.0, 0.0)), ("steering", i(0)), ("brake", ch("hmmwv/brake/HMMWV_BrakeSimple_Front.json"))]),
        (
            "veh_axle",
            "Rear axle",
            400.0,
            80.0,
            vec![("index", i(1)), ("suspension", ch("hmmwv/suspension/HMMWV_DoubleWishboneRear.json")), ("location", v3(-1.688965, 0.0, 0.0)), ("steering", i(-1)), ("driven", Value::Bool(true)), ("brake", ch("hmmwv/brake/HMMWV_BrakeSimple_Rear.json"))],
        ),
        ("veh_steering", "Steering", 540.0, 80.0, vec![]),
        ("veh_driveline", "Driveline", 680.0, 80.0, vec![]),
        ("veh_engine", "Engine", 120.0, 440.0, vec![]),
        ("veh_transmission", "Transmission", 260.0, 440.0, vec![]),
        ("veh_tire", "Tires", 400.0, 440.0, vec![]),
    ];
    for (k, n, x, y, prm) in parts {
        let id = b.add(k, n, x, y, &prm);
        b.con(id, "vehicle", v, "systems");
    }
    let t = b.add("vehicle_terrain", "Ground", 540.0, 440.0, &[]);
    b.con(t, "vehicle", v, "systems");
    let d = b.add(
        "vehicle_driver",
        "Driver",
        680.0,
        440.0,
        &[("throttle", f(FnSpec::Table { pts: vec![[0.0, 0.0], [0.5, 0.0], [1.0, 0.8], [5.9, 0.8], [6.0, 0.0], [9.0, 0.0]] })), ("braking", f(FnSpec::Step { t0: 6.0, y0: 0.0, t1: 6.2, y1: 1.0 }))],
    );
    b.con(d, "vehicle", v, "systems");
    let m = b.add("vehicle_metrics", "Performance", 680.0, 260.0, &[("v_target", n(5.0)), ("t_from", n(0.5))]);
    b.con(m, "vehicle", v, "systems");
    let s = &mut b.p.study;
    s.t_end = 9.0;
    s.dt = 2e-3;
    s.out_dt = 0.02;
    s.solver_qr = true;
    b.p
}
