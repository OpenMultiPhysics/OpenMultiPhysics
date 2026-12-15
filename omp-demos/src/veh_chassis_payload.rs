#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

/// Payload (mass in kg) on the chassis interface of a JSON-specified wheeled vehicle: a 1 t body on a 6-DOF bushing
/// at its own centre of mass, wired to the `chassis` interface, with the vehicle rolling at 6 m/s and braking.
pub fn build() -> Project {
    let mut b = B::new(
        "Payload on the chassis interface of a vehicle: mount force and tire loads",
        "A 1000 kg payload is held on the chassis of a wheeled vehicle (HMMWV from Chrono::Vehicle JSON files) by a 6-DOF bushing (k = 400 kN/m, c = 20 kN s/m per axis, 200 kN m/rad in rotation) at its own centre of mass, wired to the vehicle's chassis interface; the vehicle rolls at 6 m/s with the throttle closed and brakes from 1 s (pedal 0.3 reached at 1.5 s). The payload is an ordinary rigid body, so Newton's law applies to it: the bushing is the only thing but gravity that acts on it, F = m (a - g). \
         Checks: parked (brakes on, test variant), the mount carries the weight, m g = 9.81 kN (run: 9.806 kN, the tire loads of the loaded vehicle 35.06 kN, 7.85 kN more than with a 200 kg payload: (1000 - 200) kg x 9.81 m/s2 = 7.85 kN); while braking the horizontal mount force is the payload's m a, 3.5 kN at the mean deceleration of 3.5 m/s2 between 1.7 s and 2.3 s, the payload's mean deceleration agrees with the vehicle's to 1.2 % (the mount stretches by a few mm) and the force the bushing reports on the chassis equals m |a - g| at every output (see the test vehicle_chassis_payload_force_balance).",
    );
    let v = b.add("vehicle_json", "JSONVehicle", 360.0, 200.0, &[("init_pos", v3(0.0, 0.0, 0.6)), ("init_speed", n(6.0))]);
    let t = b.add("vehicle_terrain", "Ground", 200.0, 380.0, &[]);
    let d = b.add(
        "vehicle_driver",
        "Driver",
        520.0,
        380.0,
        &[("steering", f(FnSpec::Const { v: 0.0 })), ("throttle", f(FnSpec::Const { v: 0.0 })), ("braking", f(FnSpec::Step { t0: 1.0, y0: 0.0, t1: 1.5, y1: 0.3 }))],
    );
    b.con(t, "vehicle", v, "systems");
    b.con(d, "vehicle", v, "systems");
    let load = b.add("body", "Payload", 600.0, 60.0, &[("mass_mode", ch("Given mass and inertia")), ("mass", n(1000.0)), ("inertia", v3(100.0, 100.0, 100.0)), ("pos", v3(-0.8, 0.0, 1.5)), ("vel", v3(6.0, 0.0, 0.0))]);
    b.set_geom(load, box_asset("Payload", [0.0; 3], [1.2, 1.2, 1.0], [0.0; 3]));
    let mount = b.add(
        "bushing",
        "Mount",
        480.0,
        60.0,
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
