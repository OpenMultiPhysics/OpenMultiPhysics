//! PID Controller driving the film coefficient of a Convection (ctl_pid → th_convection h: fan-speed control of
//! cooling). A thermal mass (C = 500 J/K) heated by a constant Q = 400 W loses heat to ambient (T_a = 293.15 K, A = 1 m²)
//! through h·A·(T − T_a). With reverse action (more airflow lowers the temperature) and integral action (K_p = 20,
//! K_i = 2, h in [1, 200]) the temperature settles on the setpoint T_sp = 313.15 K and the steady heat balance gives
//! h = Q / (A·(T_sp − T_a)) = 20 W/(m²·K). The output limits clamp h at its minimum while the mass warms up. Run for
//! 600 s at dt = 0.5 s. Tolerances: 0.01 K on the setpoint, 0.5 % on the film coefficient and the heat flow (the
//! integrator has settled after 600 s).

use crate::common::*;

#[test]
fn pi_fan_control_holds_the_setpoint_with_the_analytic_film_coefficient() {
    let (q, ta, sp) = (400.0, 293.15, 313.15);
    let res = run(&pid_fan_plant(q, 200.0), 0);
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
