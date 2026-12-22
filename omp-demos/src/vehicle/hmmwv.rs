use crate::prelude::*;

pub fn build() -> Project {
    let mut b = B::new("HMMWV", "After demo_VEH_HMMWV: the full HMMWV model (double-wishbone suspensions, Pitman-arm steering, shafts power-train, TMeasy tires) accelerates on flat rigid terrain with an open-loop throttle ramp (0.7 from 2 s), then brakes with the pedal at 0.5 from 6.5 s. There is no ABS: at the 0.5 pedal the front wheels keep rolling (slip −0.04 to −0.06), while the lightly loaded rear wheels, free to turn against each other through the open differentials, lock from about 6.9 s (slip −1, the 2000 N·m brake torque at each rear wheel) until the stop; the vehicle stays straight (yaw below 0.01 rad). Mean deceleration 4.7 m/s² (0.48 g, 5.15 m/s² from 6.5 to 7.5 s), stop 2.3 s and 13.6 m after the pedal is first pressed at 6.0 s. Checks (Newton): the four tire loads add up to 25.2 kN at rest, a vehicle mass of 2.57 t (the vehicle weight), and the sum of the longitudinal tire forces divided by that mass gives the measured acceleration to about 5 % (2.60 t from the forces at 2.5 s, 2.59 t while braking at 7.0 s); the vehicle ends at rest 41.4 m from the start. Performance (vehicle_metrics, from 1 s): 10 m/s reached after 4.5 s, stopping distance 13.4 m and stopping time 2.3 s measured from the brake input crossing 0.1 (6.1 s), yaw rate below 0.03 rad/s, roll below 0.12°.");
    let v = b.add("vehicle_wheeled", "HMMWV", 360.0, 200.0, &[("model", ch("HMMWV (full)")), ("init_pos", v3(0.0, 0.0, 0.6))]);
    let t = b.add("vehicle_terrain", "Ground", 200.0, 380.0, &[("type", ch("Flat rigid"))]);
    let d = b.add("vehicle_driver", "Driver", 520.0, 380.0, &[
        ("throttle", f(FnSpec::Table { pts: vec![[0.0, 0.0], [1.0, 0.0], [2.0, 0.7], [6.0, 0.7], [6.1, 0.0]] })),
        ("braking", f(FnSpec::Table { pts: vec![[0.0, 0.0], [6.0, 0.0], [6.5, 0.5], [10.0, 0.5]] })),
    ]);
    b.con(t, "vehicle", v, "systems");
    b.con(d, "vehicle", v, "systems");
    let m = b.add("vehicle_metrics", "Performance", 680.0, 260.0, &[("v_target", n(10.0)), ("t_from", n(1.0))]);
    b.con(m, "vehicle", v, "systems");
    let s = &mut b.p.study;
    s.t_end = 10.0;
    s.dt = 2e-3;
    s.out_dt = 0.02;
    s.solver_qr = true;
    b.p
}
