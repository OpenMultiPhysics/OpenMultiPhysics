#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

/// The vehicle of `veh_chassis_payload`, assembled from subsystem components (the HMMWV template files: chassis, two
/// double-wishbone axles, Pitman-arm steering, 2WD driveline, shafts engine and transmission, TMeasy tires) with the same
/// payload, mount and driver, and a performance analysis.
pub fn build() -> Project {
    let mut b = B::new(
        "Assembled vehicle with a payload on the chassis interface",
        "The vehicle of the JSON example 'Payload on the chassis interface of a vehicle', assembled on the map from its subsystem templates (chassis, front and rear axle, steering, driveline, engine, transmission, tires) with the same 1000 kg payload on the same bushing, wired to the chassis interface of the assembled vehicle, the same driver (6 m/s, brakes from 1 s, pedal 0.3 from 1.5 s) and a performance analysis. Both are built from the same Chrono::Vehicle files, but in a different order, so the two runs agree to round-off grown through the tire and brake models while braking: chassis position to about 1e-6 m, speed to 2e-5 m/s, pitch to 1e-7 rad and the mount force to 0.3 N of several kN (see the test vehicle_assembled_matches_template). The performance analysis reports the maximum speed and deceleration, the time to 5 m/s (zero here, the vehicle starts above it) and the stop after the brake input passes 0.1 (with the payload at this pedal: 1.78 s over 4.50 m); the stopping distance is the integral of the speed from the first sample with brake input above 0.1 until the speed drops below 0.1 m/s.",
    );
    let v = b.add("vehicle_custom", "Vehicle", 400.0, 260.0, &[("init_pos", v3(0.0, 0.0, 0.6)), ("init_speed", n(6.0))]);
    let parts: Vec<(&str, &str, f32, f32, Vec<(&str, Value)>)> = vec![
        ("veh_chassis", "Chassis", 120.0, 80.0, vec![]),
        ("veh_axle", "Front axle", 260.0, 80.0, vec![("index", i(0)), ("suspension", ch("hmmwv/suspension/HMMWV_DoubleWishboneFront.json")), ("location", v3(1.688965, 0.0, 0.0)), ("steering", i(0)), ("brake", ch("hmmwv/brake/HMMWV_BrakeSimple_Front.json"))]),
        ("veh_axle", "Rear axle", 400.0, 80.0, vec![("index", i(1)), ("suspension", ch("hmmwv/suspension/HMMWV_DoubleWishboneRear.json")), ("location", v3(-1.688965, 0.0, 0.0)), ("steering", i(-1)), ("driven", Value::Bool(true)), ("brake", ch("hmmwv/brake/HMMWV_BrakeSimple_Rear.json"))]),
        ("veh_steering", "Steering", 540.0, 80.0, vec![]),
        ("veh_driveline", "Driveline", 680.0, 80.0, vec![]),
        ("veh_engine", "Engine", 120.0, 440.0, vec![]),
        ("veh_transmission", "Transmission", 260.0, 440.0, vec![]),
        ("veh_tire", "Tires", 400.0, 440.0, vec![]),
    ];
    for (k, name, x, y, prm) in parts {
        let id = b.add(k, name, x, y, &prm);
        b.con(id, "vehicle", v, "systems");
    }
    let t = b.add("vehicle_terrain", "Ground", 540.0, 440.0, &[]);
    b.con(t, "vehicle", v, "systems");
    let d = b.add(
        "vehicle_driver",
        "Driver",
        680.0,
        440.0,
        &[("steering", f(FnSpec::Const { v: 0.0 })), ("throttle", f(FnSpec::Const { v: 0.0 })), ("braking", f(FnSpec::Step { t0: 1.0, y0: 0.0, t1: 1.5, y1: 0.3 }))],
    );
    b.con(d, "vehicle", v, "systems");
    let m = b.add("vehicle_metrics", "Performance", 680.0, 260.0, &[("v_target", n(5.0)), ("t_from", n(0.5))]);
    b.con(m, "vehicle", v, "systems");
    let load = b.add("body", "Payload", 600.0, 20.0, &[("mass_mode", ch("Given mass and inertia")), ("mass", n(1000.0)), ("inertia", v3(100.0, 100.0, 100.0)), ("pos", v3(-0.8, 0.0, 1.5)), ("vel", v3(6.0, 0.0, 0.0))]);
    b.set_geom(load, box_asset("Payload", [0.0; 3], [1.2, 1.2, 1.0], [0.0; 3]));
    let mount = b.add(
        "bushing",
        "Mount",
        480.0,
        200.0,
        &[("loc_mode", ch("Relative to A")), ("offset", v3(0.0, 0.0, 0.0)), ("type", ch("Generic (6 DOF)")), ("kt", v3(4e5, 4e5, 4e5)), ("ct", v3(2e4, 2e4, 2e4)), ("kr", v3(2e5, 2e5, 2e5)), ("cr", v3(2e3, 2e3, 2e3))],
    );
    b.con(mount, "A", load, "frame");
    b.con(mount, "B", v, "chassis");
    let s = &mut b.p.study;
    s.t_end = 4.0;
    s.dt = 5e-4;
    s.out_dt = 0.02;
    s.solver_qr = true;
    b.p
}
