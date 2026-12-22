use crate::prelude::*;

/// A utility vehicle accelerating at full throttle with the rear-wheel-drive driveline (open differential) and with the simple kinematic driveline.
pub fn build() -> Project {
    let mut b = B::new(
        "Utility vehicle launch - rear-wheel-drive and simple drivelines (cases)",
        "A 0.9 t utility vehicle (Chrono's Gator model) accelerates from rest at full throttle on flat rigid ground. The driveline template is the case choice parameter [drive]: 'RWD' (a rear driveline with differential built from shafts, torque split to the two rear wheels by the open differential) and 'Simple' (kinematic driveline of the rear axle). Checks: (1) the front wheels are not driven, so their drive torque is 0 and their longitudinal tire force is only the rolling resistance (-86 / -92 N for RWD), while the rear wheels carry the whole drive force; (2) Newton's second law for the vehicle: the sum of the four longitudinal tire forces equals m a_x, with the mass m = sum of the tire loads / g = 906 kg (RWD, 1.0 to 1.5 s): 3012 N against m a_x = 3004 N (+0.3 %), and 2935 N against 3012 N (-2.6 %) for 'Simple'; (3) every driven wheel transmits its torque through the contact patch, F_x = T / R_eff with the effective rolling radius of the tire R_eff = 0.29 to 0.30 m (averaged over 1.0 to 2.5 s, RWD: 379 N m gives 1312 N and 1266 N; Simple: 464 N m gives 1554 N and 1551 N). The open differential of 'RWD' splits the torque equally (444 / 444 N m from 1.0 to 1.5 s) while the wheel speeds differ (the right rear wheel spins up first: 39.8 against 10.8 rad/s at 1.0 s, so its force lags while it accelerates); the simple driveline splits it equally as well; both drivelines reach the engine speed limit (380 to 400 rad/s) and the top speed of 7.9 m/s after about 3.2 s. Performance (vehicle_metrics): the time to 5 m/s is 1.58 s (RWD) and 1.44 s (Simple), the maximum speed 7.9 / 8.0 m/s; the maximum lateral acceleration and roll angle of this component include the landing from the 0.6 m drop height.",
    );
    let v = b.add("vehicle_wheeled", "Gator", 360.0, 200.0, &[("model", ch("Gator utility vehicle")), ("drive", Value::Param("drive".into())), ("init_pos", v3(0.0, 0.0, 0.6))]);
    let t = b.add("vehicle_terrain", "Track", 200.0, 380.0, &[("type", ch("Flat rigid")), ("length", n(100.0)), ("width", n(50.0))]);
    let d = b.add("vehicle_driver", "Driver", 520.0, 380.0, &[("throttle", f(FnSpec::Const { v: 1.0 })), ("steering", f(FnSpec::Const { v: 0.0 })), ("braking", f(FnSpec::Const { v: 0.0 }))]);
    b.con(t, "vehicle", v, "systems");
    b.con(d, "vehicle", v, "systems");
    let m = b.add("vehicle_metrics", "Performance", 680.0, 260.0, &[("v_target", n(5.0)), ("t_from", n(0.0))]);
    b.con(m, "vehicle", v, "systems");
    b.p.cases.cases = vec![Case { name: "RWD".into(), active: true }, Case { name: "Simple".into(), active: true }];
    b.p.cases.choice_params = vec![ChoiceCaseParam { name: "drive".into(), description: "driveline template".into(), options: vec!["AWD".into(), "RWD".into(), "FWD".into(), "Simple".into(), "AWD 6x6".into(), "AWD 8x8".into(), "Simple XWD".into()], values: vec!["RWD".into(), "Simple".into()] }];
    let s = &mut b.p.study;
    s.t_end = 6.0;
    s.dt = 2e-3;
    s.out_dt = 0.02;
    s.solver_qr = true;
    b.p
}
