#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, ChoiceCaseParam, FnSpec, Project, StudyKind, Value};

/// Sedan coasting down from 13 m/s with the brake released, once with the Simple and once with the Shafts
/// brake template: a released brake must carry no torque, so both cases must give the same coast-down.
pub fn build() -> Project {
    let mut b = B::new(
        "Sedan coast-down - Simple and Shafts brake templates with the brake released (cases)",
        "A sedan (TMeasy tires, automatic shafts transmission, aerodynamic drag off) starts at 13 m/s on flat rigid ground (friction 0.9) and coasts for 4 s with throttle, brake and steering at zero. The brake template is the case choice parameter [brake]: 'Simple' applies the brake torque directly, 'Shafts' couples each wheel axle to the upright through a shaft clutch whose torque limit is the braking input times the maximum brake torque. \
Check: with the brake released both templates must carry no torque, so the two cases must coast down identically. Run: speed 13 -> 11.07 m/s after 4 s in both cases (difference below 2e-5 m/s at any time), wheel spin 34.0 rad/s at the end, front longitudinal slip below 1 % (the free rear wheels oscillate at about 4.5 Hz with up to ±5 % slip in both cases), i.e. a mean deceleration of 0.48 m/s^2. \
Estimate of that deceleration: the rolling resistance of the TMeasy tires (coefficient f = 0.01, mass m = sum of the tire loads / g = 1683 kg) gives f g = 0.10 m/s^2, and the drag torque of the closed-throttle engine in second gear (about 90 N m at each front wheel in the run, 550 N at the 0.325 m wheel radius) adds 0.33 m/s^2: 0.43 m/s^2 against the 0.48 m/s^2 of the run. \
With a direct linear solver (wheeled vehicles need one) a Shafts brake with any nonzero braking input is a rigid lock that skids the wheels; for partial braking use the Simple brake (the model check says so).",
    );
    let v = b.add("vehicle_wheeled", "Sedan", 360.0, 200.0, &[("model", ch("Sedan")), ("tire", ch("TMeasy")), ("brake", Value::Param("brake".into())), ("cd", n(0.0)), ("init_pos", v3(0.0, 0.0, 0.22)), ("init_speed", n(13.0))]);
    let t = b.add("vehicle_terrain", "Road", 200.0, 380.0, &[("type", ch("Flat rigid")), ("length", n(200.0)), ("width", n(200.0)), ("friction", n(0.9))]);
    let d = b.add(
        "vehicle_driver",
        "Driver",
        520.0,
        380.0,
        &[("type", ch("Open-loop inputs")), ("throttle", f(FnSpec::Const { v: 0.0 })), ("braking", f(FnSpec::Const { v: 0.0 })), ("steering", f(FnSpec::Const { v: 0.0 }))],
    );
    b.con(t, "vehicle", v, "systems");
    b.con(d, "vehicle", v, "systems");
    b.p.cases.cases = vec![Case { name: "Simple".into(), active: true }, Case { name: "Shafts".into(), active: true }];
    b.p.cases.choice_params = vec![ChoiceCaseParam { name: "brake".into(), description: "brake template".into(), options: vec!["Shafts".into(), "Simple".into()], values: vec!["Simple".into(), "Shafts".into()] }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 4.0;
    s.dt = 2e-3;
    s.out_dt = 0.05;
    s.solver_qr = true;
    b.p
}
