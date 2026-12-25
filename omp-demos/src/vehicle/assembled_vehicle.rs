use crate::prelude::*;

pub fn build() -> Project {
    let mut b = B::new(
        "Vehicle assembled from subsystems",
        "How quickly does this 2.57 t vehicle reach speed, how far does it need to stop, and what does a harder brake pedal do without ABS? A wheeled vehicle is wired on the map from Chrono::Vehicle subsystem templates (HMMWV chassis, double-wishbone axles, Pitman-arm steering, rear-wheel driveline, shafts engine, automatic transmission, TMeasy tires); the driver opens the throttle to 0.8 from 0.5 s, releases it at 6 s and brakes with 0.2 pedal on flat ground. The performance analysis reports acceleration, stopping distance and ride values. Run: 5 m/s after 2.16 s (from 0.5 s), 11.8 m/s at 6.1 s, then a stop in 22.9 m and 4.04 s (mean deceleration 11.8 / 4.04 = 2.9 m/s^2; v^2 / (2 s) = 3.05 m/s^2, a 4 % difference; a brief spike of 8.8 m/s^2 at 9.0 s). Checks: the four tire loads add up to 25.2 kN at rest (the weight) and the longitudinal tire force over the mass reproduces the acceleration (10.1 kN / 2.57 t = 3.9 m/s^2 at 3 s, run 3.87; 5.6 kN / 2.57 t = 2.2 m/s^2 at 5 s, run 2.24). Pedal study (change the brake table of the driver): 0.2, 0.3, 0.4, 0.6 and 1.0 stop in 22.9, 17.2, 14.6, 12.0 and 13.6 m; the rear wheels already lock part of the time at 0.3, and at full pedal all four lock and the stop gets longer again. The rear axle is driven, so with the throttle released its braking slip includes engine braking.",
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
