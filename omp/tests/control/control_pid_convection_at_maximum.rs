//! PID Controller driving the film coefficient of a Convection (ctl_pid → th_convection h) when the cooling demand
//! exceeds the output limit. A thermal mass (C = 500 J/K) heated by Q = 400 W loses heat to ambient (T_a = 293.15 K,
//! A = 1 m²) through h·A·(T − T_a); with the output limited to h_max = 15 W/(m²·K), below the 20 needed for the setpoint
//! 313.15 K, h sits at h_max and the temperature follows T_a + Q/(A·h_max) = 319.82 K (0.02 K, run for 600 s at
//! dt = 0.5 s), above the setpoint. The integral stops at the limit (anti-windup): it stays within [0, h_max),
//! tiny compared with what 600 s of error would add (K_i·e·t ≈ 2·6.7 K·600 s ≈ 8000).

use crate::common::*;

#[test]
fn convection_at_its_maximum_leaves_the_temperature_above_the_setpoint() {
    let (q, ta) = (400.0, 293.15);
    let h_max = 15.0;
    let res = run(&pid_fan_plant(q, h_max), 0);
    assert!(rel(last(&res, "FanPID", "output"), h_max) < 1e-9);
    let t = last(&res, "Mass", "temperature");
    assert!((t - (ta + q / h_max)).abs() < 0.02, "temperature {t} K vs {} K", ta + q / h_max);
    // the integral stopped at the limit (no wind-up): it remains non-negative and strictly below h_max = 15
    let integ = last(&res, "FanPID", "integral term");
    assert!(integ >= 0.0 && integ < h_max, "integral {integ} not bounded in [0, {h_max})");
}
