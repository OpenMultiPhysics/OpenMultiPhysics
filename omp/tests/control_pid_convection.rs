//! PID Controller driving the film coefficient of a Convection (ctl_pid → th_convection h: fan-speed control of
//! cooling). A thermal mass heated by a constant Q loses heat to ambient through h·A·(T − T_a). With reverse action
//! (more airflow lowers the temperature) and integral action the temperature settles on the setpoint and the
//! steady heat balance gives h = Q / (A·(T_sp − T_a)); the output limits clamp h (at its minimum while the mass
//! warms up, at its maximum when the cooling demand exceeds it, where the temperature follows T_a + Q/(A·h_max)).

mod common;
use common::*;

fn plant(q: f64, h_max: f64) -> Project {
    let (ta, sp) = (293.15, 313.15);
    let mut b = B::new("PID fan cooling", "");
    let m = b.add("th_mass", "Mass", 0.0, 0.0, &[("c", n(500.0)), ("T0", n(ta))]);
    let cv = b.add("th_convection", "Fan", 150.0, 0.0, &[("h", n(10.0)), ("area", n(1.0)), ("Tf", f(FnSpec::Const { v: ta }))]);
    let src = b.add("th_heat_source", "Load", -150.0, 0.0, &[("P", f(FnSpec::Const { v: q }))]);
    b.add(
        "ctl_pid",
        "FanPID",
        -150.0,
        -120.0,
        &[
            ("meas", Value::Text("Mass | temperature".into())),
            ("sp", f(FnSpec::Const { v: sp })),
            ("target", Value::Text("Fan | h".into())),
            ("action", ch("Reverse (more output lowers the measurement)")),
            ("kp", n(20.0)),
            ("ki", n(2.0)),
            ("u_min", n(1.0)),
            ("u_max", n(h_max)),
        ],
    );
    b.con(cv, "surface", m, "node");
    b.con(src, "node", m, "node");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 600.0;
    p.study.dt = 0.5;
    p.study.out_dt = 5.0;
    p
}

#[test]
fn pi_fan_control_holds_the_setpoint_with_the_analytic_film_coefficient() {
    let (q, ta, sp) = (400.0, 293.15, 313.15);
    let res = run(&plant(q, 200.0), 0);
    let t = last(&res, "Mass", "temperature");
    assert!((t - sp).abs() < 0.01, "temperature {t} K vs setpoint {sp} K");
    // steady heat balance: Q = h·A·(T_sp − T_a)
    let h = last(&res, "FanPID", "output");
    assert!(rel(h, q / (sp - ta)) < 5e-3, "film coefficient {h} vs {}", q / (sp - ta));
    assert!(rel(last(&res, "Fan", "heat flow"), q) < 5e-3, "heat flow {}", last(&res, "Fan", "heat flow"));
    // the output never leaves its limits (the minimum holds while the mass warms up)
    let u = channel(&res, "FanPID", "output");
    assert!(u.iter().all(|x| *x >= 1.0 - 1e-9 && *x <= 200.0 + 1e-9));
    assert!(u[1] < 1.0 + 1e-9, "output {} while cold", u[1]);
}

#[test]
fn convection_at_its_maximum_leaves_the_temperature_above_the_setpoint() {
    let (q, ta) = (400.0, 293.15);
    let h_max = 15.0;
    let res = run(&plant(q, h_max), 0);
    assert!(rel(last(&res, "FanPID", "output"), h_max) < 1e-9);
    let t = last(&res, "Mass", "temperature");
    assert!((t - (ta + q / h_max)).abs() < 0.05, "temperature {t} K vs {} K", ta + q / h_max);
    // the integral stopped at the limit (no wind-up): it stays small compared with what 600 s of error would add
    assert!(last(&res, "FanPID", "integral term").abs() < 50.0, "integral {}", last(&res, "FanPID", "integral term"));
}
