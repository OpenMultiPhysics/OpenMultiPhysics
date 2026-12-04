//! PID Controller with integral action driving a torque source on an inertia J = 2 kg·m² with viscous drag
//! b = 4 N·m·s/rad (speed reference r = 10 rad/s, K_p = 20, K_i = 100): with integral action the steady-state error
//! vanishes, ω → r and the torque → b·r = 40 N·m (0.1 % on the speed, 0.5 % on the output). At an output limit below
//! b·r (20 N·m) the torque clamps (exactly at the limit), the speed settles at lim/b = 5 rad/s (0.5 %) and the
//! integral term stays at zero (anti-windup, |I| < 1e-6).

use crate::common::*;

#[test]
fn integral_action_removes_the_error_and_the_output_clamps_without_windup() {
    let (j, bd, r) = (2.0, 4.0, 10.0);
    // PI: zero steady-state error, torque → b·r
    let res = run(&pid_shaft_plant(j, bd, r, 20.0, 100.0, 1000.0), 0);
    assert!(rel(last(&res, "Wheel", "speed"), r) < 1e-3, "speed {}", last(&res, "Wheel", "speed"));
    assert!(rel(last(&res, "Cruise", "output"), bd * r) < 5e-3, "output {}", last(&res, "Cruise", "output"));
    // torque limit below b·r: the output sits at the limit, the speed settles at lim / b and the integral stays at zero
    let lim = 20.0;
    let res = run(&pid_shaft_plant(j, bd, r, 20.0, 100.0, lim), 0);
    assert!(rel(last(&res, "Cruise", "output"), lim) < 1e-9, "output {}", last(&res, "Cruise", "output"));
    assert!(rel(last(&res, "Wheel", "speed"), lim / bd) < 5e-3, "speed {}", last(&res, "Wheel", "speed"));
    assert!(last(&res, "Cruise", "integral term").abs() < 1e-6, "integral {}", last(&res, "Cruise", "integral term"));
    assert!(channel(&res, "Cruise", "output").iter().all(|u| *u <= lim + 1e-9));
}
