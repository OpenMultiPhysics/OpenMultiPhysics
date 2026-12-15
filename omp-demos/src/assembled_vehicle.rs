#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new(
        "Vehicle assembled from subsystems",
        "A wheeled vehicle built on the model map from Chrono::Vehicle subsystem templates (HMMWV chassis, double-wishbone axles, Pitman-arm steering, 2WD driveline, shafts engine and automatic transmission, TMeasy tires), accelerating and then braking on flat ground. The performance analysis reports acceleration time, stopping distance and ride metrics. The stopping distance is for the brake pedal at 0.2 from 6.0 s (24.6 m and 4.12 s from 12.4 m/s): there is no ABS, and the 4000 N·m brakes lock the wheels at pedal levels from about 0.4 (rear) so that a full-pedal stop would be much longer than the tire friction allows. The rear axle is driven: with the throttle released its wheel slip (−0.43, front axle −0.16) includes engine braking. Checks: the four tire loads add up to 25.2 kN at rest (2.57 t) and the longitudinal tire force over that mass reproduces the acceleration (6.66 kN / 2.57 t = 2.6 m/s^2 at 3 s, run 2.57; 5.0 kN / 2.62 t = 1.9 m/s^2 at 5 s, run 1.91); the stop from 12.4 m/s in 4.12 s over 24.6 m is a mean deceleration 12.4 / 4.12 = 3.0 m/s^2, and v^2 / (2 s) = 3.1 m/s^2 agrees to 4 % (a constant deceleration would give the same value; the peak is 5.3 m/s^2).",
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
        &[("throttle", f(FnSpec::Table { pts: vec![[0.0, 0.0], [0.5, 0.0], [1.0, 0.8], [5.9, 0.8], [6.0, 0.0], [14.0, 0.0]] })), ("braking", f(FnSpec::Step { t0: 6.0, y0: 0.0, t1: 6.2, y1: 0.2 }))],
    );
    b.con(d, "vehicle", v, "systems");
    let m = b.add("vehicle_metrics", "Performance", 680.0, 260.0, &[("v_target", n(5.0)), ("t_from", n(0.5))]);
    b.con(m, "vehicle", v, "systems");
    let s = &mut b.p.study;
    s.t_end = 14.0;
    s.dt = 2e-3;
    s.out_dt = 0.02;
    s.solver_qr = true;
    b.p
}
