use crate::prelude::*;

/// A MAN 5t truck accelerating from rest at full throttle with the engine template 'Simple map' (torque map, six-speed automatic transmission) and 'Simple'
/// (torque limit and power limit, one gear).
pub fn build() -> Project {
    let mut b = B::new(
        "Truck acceleration - Simple map and Simple engine templates (cases)",
        "A MAN 5t truck (9.7 t) accelerates from rest at full throttle on flat rigid ground. The engine and transmission template are the case choice parameters [engine] and [transmission]: case 'Simple map' uses the torque map of the engine with the six-speed automatic transmission with simple map (shift points on engine speed), case 'Simple' the constant-power engine with a single gear. Chrono's simple engine gives the torque T = min(T_max, P_max / omega) x throttle with T_max = 890 N m and P_max = 188 kW, so at full throttle the engine power is P_max as soon as omega exceeds the corner speed P_max / T_max = 211 rad/s (2017 rpm; the torque at the start is 890 N m). Power-limited acceleration (Gillespie, Fundamentals of Vehicle Dynamics) follows from the energy balance: the kinetic energy m v^2 / 2 equals the engine work (integral of P dt) minus the work against rolling resistance and tire slip, so v = sqrt(2 eta P t / m) at constant power, with the efficiency eta = 1 - f m g s / integral(P dt) and f the effective resistance coefficient. Run ('Simple map' / 'Simple', mass m = sum of the tire loads / g = 9.64 t): engine power 188.0 kW at all times after the first second for 'Simple' (mean about 172 kW, peak 183 kW for the map), torque 890 N m at the start of 'Simple', speed 17.39 / 18.09 m/s and distance 112.2 / 117.8 m after 10 s (the lossless constant-power value sqrt(2 P t / m) = 19.7 m/s is 8 % higher), kinetic energy 0.85 / 0.84 of the engine work, i.e. an effective resistance coefficient f = 0.024 / 0.026 (the tire rolling resistance plus slip losses). The Shafts engine and the automatic transmission with shafts of this component are not provided for this truck by Chrono::Vehicle; it uses the simple map engine instead. Performance (vehicle_metrics): the time to 10 m/s is 3.7 s (Simple map) and 3.2 s (Simple), the maximum speed 17.3 / 18.1 m/s.",
    );
    let v = b.add("vehicle_wheeled", "Truck", 360.0, 200.0, &[("model", ch("MAN 5t truck")), ("engine", Value::Param("engine".into())), ("transmission", Value::Param("transmission".into())), ("init_pos", v3(0.0, 0.0, 0.6))]);
    let t = b.add("vehicle_terrain", "Road", 200.0, 380.0, &[("type", ch("Flat rigid")), ("length", n(400.0)), ("width", n(100.0))]);
    let d = b.add("vehicle_driver", "Driver", 520.0, 380.0, &[("throttle", f(FnSpec::Const { v: 1.0 })), ("steering", f(FnSpec::Const { v: 0.0 })), ("braking", f(FnSpec::Const { v: 0.0 }))]);
    b.con(t, "vehicle", v, "systems");
    b.con(d, "vehicle", v, "systems");
    let m = b.add("vehicle_metrics", "Performance", 680.0, 260.0, &[("v_target", n(10.0)), ("t_from", n(0.0))]);
    b.con(m, "vehicle", v, "systems");
    b.p.cases.cases = vec![Case { name: "Simple map".into(), active: true }, Case { name: "Simple".into(), active: true }];
    b.p.cases.choice_params = vec![
        ChoiceCaseParam { name: "engine".into(), description: "engine template".into(), options: vec!["Shafts".into(), "Simple map".into(), "Simple".into()], values: vec!["Simple map".into(), "Simple".into()] },
        ChoiceCaseParam {
            name: "transmission".into(),
            description: "transmission template".into(),
            options: vec!["Automatic (shafts)".into(), "Automatic (simple map)".into()],
            values: vec!["Automatic (simple map)".into(), "Automatic (simple map)".into()],
        },
    ];
    let s = &mut b.p.study;
    s.t_end = 10.0;
    s.dt = 2e-3;
    s.out_dt = 0.02;
    s.solver_qr = true;
    b.p
}
