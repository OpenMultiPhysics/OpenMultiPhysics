use crate::prelude::*;

pub const RADIUS: f64 = 30.0;
pub const SPEED: f64 = 13.0;

/// Steady circular driving of the sedan with three tire models as cases: TMeasy, TMsimple and Pacejka 02.
pub fn build() -> Project {
    let mut b = B::new(
        "Sedan on a circle - TMeasy, TMsimple and Pacejka 02 tires (cases)",
        "A sedan drives a circle of radius R = 30 m at 13 m/s with Chrono's path-follower driver (speed PI controller, lateral PID), on flat rigid ground. The tire model is the case choice parameter [tire]: TMeasy, TMsimple (both after Rill, Road Vehicle Dynamics) and the Pacejka Magic Formula 2002 (Pacejka, Tire and Vehicle Dynamics). Steady state (mean over 5 to 10 s): a point mass on a circle needs the centripetal acceleration v^2 / R = 13^2 / 30 = 5.63 m/s^2 (0.57 g), so the tires must carry a total lateral force m v^2 / R; the vertical loads must add up to the weight. Run (tire force Fz summed over the four wheels, mass m = sum Fz / g = 1679 kg; the lateral tire forces are in the wheel frames, which are rotated by the small steer and slip angles): lateral acceleration 5.667 / 5.675 / 5.675 m/s^2 (+0.6 %), sum Fz = 16.47 kN (the weight, in every case), sum Fy = 9471 / 9486 / 9505 N against m a_y = 9512 / 9521 / 9531 N (-0.4 / -0.4 / -0.3 %), roll angle 1.7 / 1.7 / 2.0 deg. The tire models differ in the slip angle they need for the same force: front left -2.6 / -2.1 / -1.7 deg, rear left -3.2 / -2.9 / -2.7 deg (the open front differential gives both driven front wheels the same torque, 122 N m each). Chrono::Vehicle provides the Pacejka 89, Fiala, ANCF and Reissner tires for the HMMWV model only, so they are not used here. Performance (vehicle_metrics, from 5 s, steady circle): maximum lateral acceleration 5.70 / 5.70 / 5.93 m/s² (the first two against v²/R = 5.63), maximum yaw rate 0.439 / 0.439 / 0.443 rad/s (v/R = 0.433), maximum roll angle 1.8 / 1.7 / 2.1°.",
    );
    let v = b.add("vehicle_wheeled", "Sedan", 360.0, 200.0, &[("model", ch("Sedan")), ("tire", Value::Param("tire".into())), ("init_pos", v3(0.0, 0.0, 0.22)), ("init_speed", n(SPEED))]);
    let t = b.add("vehicle_terrain", "Road", 200.0, 380.0, &[("type", ch("Flat rigid")), ("length", n(200.0)), ("width", n(200.0))]);
    let d = b.add("vehicle_driver", "Driver", 520.0, 380.0, &[("type", ch("Path follower")), ("path", ch("Circle")), ("radius", n(RADIUS)), ("path_length", n(20.0)), ("speed", f(FnSpec::Const { v: SPEED }))]);
    b.con(t, "vehicle", v, "systems");
    b.con(d, "vehicle", v, "systems");
    let m = b.add("vehicle_metrics", "Performance", 680.0, 260.0, &[("v_target", n(20.0)), ("t_from", n(5.0))]);
    b.con(m, "vehicle", v, "systems");
    b.p.cases.cases = vec![Case { name: "TMeasy".into(), active: true }, Case { name: "TMsimple".into(), active: true }, Case { name: "Pacejka 02".into(), active: true }];
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "tire".into(),
        description: "tire model".into(),
        options: vec!["TMeasy".into(), "Pacejka 89".into(), "Pacejka 02".into(), "Fiala".into(), "TMsimple".into(), "Rigid".into(), "Rigid mesh".into(), "ANCF shell".into(), "Reissner shell".into()],
        values: vec!["TMeasy".into(), "TMsimple".into(), "Pacejka 02".into()],
    }];
    let s = &mut b.p.study;
    s.t_end = 10.0;
    s.dt = 2e-3;
    s.out_dt = 0.02;
    s.solver_qr = true;
    b.p
}
