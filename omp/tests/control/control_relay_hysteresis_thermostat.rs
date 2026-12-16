//! Hysteresis relay, state machine and indexed select in the thermostat example: a thermal mass (C = 500 J/K, G = 10 W/K to
//! 300 K, heater 1000 W, so tau = C/G = 50 s and the full-power asymptote T_inf = 400 K) is warmed at full power until the state
//! machine hands over at 335 K, then a Schmitt relay (error 340 K - T: on at +5 K, off at -5 K) switches the heater between
//! 335 K and 345 K. First-order heating and cooling between the thresholds give the closed forms
//!   warm-up      t_w   = tau ln((T_inf - 300)/(T_inf - 335)) = 21.54 s,
//!   first off    t_off = tau ln((T_inf - 300)/(T_inf - 345)) = 29.93 s,
//!   on-time      t_on  = tau ln((T_inf - 335)/(T_inf - 345)) = 8.35 s,
//!   off-time     t_of  = tau ln((345 - 300)/(335 - 300))     = 12.57 s,  period 20.92 s, duty 39.9 %,
//! and the mean power over whole cycles is P t_on/(t_on + t_of) = 399.3 W (= G (340 K - 300 K), the loss at the mean temperature).
//! The relay is evaluated at every 0.05 s study step but recorded every 0.1 s, so a switching instant is known to 0.1 s and the
//! error at a recorded switching sample to about 0.12 K (the temperature moves 0.11 K per sample at the thresholds); the checks
//! below use 0.2 s for times and 0.2 K for the thresholds, 1.5 % for the mean power. The selector (indexed select) must pass the
//! full-power command in state 1 and the relay power in state 2, exactly.

use crate::common::*;

#[test]
fn thermostat_relay_switches_at_its_thresholds_and_follows_the_first_order_limit_cycle() {
    let (c, g, p_heat, t_amb) = (500.0, 10.0, 1000.0, 300.0);
    let (t_lo, t_hi) = (335.0, 345.0);
    let tau = c / g;
    let t_inf = t_amb + p_heat / g;
    let r = run(&demo_id("ctl_thermostat_relay_state_machine"), 0);
    let t = r.time.clone();
    let err = channel(&r, "Error", "out");
    let out = channel(&r, "Thermostat", "out");
    let mode = channel(&r, "Mode", "out");
    let cmd = channel(&r, "HeaterAct", "command");
    assert!(t.len() > 1400, "{} samples", t.len());

    // relay: it changes state only at its thresholds and holds otherwise (margin 0.2 K for the 0.1 s recording and 0.05 s step)
    let (on_err, off_err, margin) = (340.0 - t_lo, 340.0 - t_hi, 0.2);
    let mut switches = Vec::new();
    for i in 1..t.len() {
        if out[i] != out[i - 1] {
            if out[i] > 0.5 {
                assert!(
                    err[i - 1] > on_err - margin && err[i] > on_err - margin,
                    "switch on at t = {} with errors {} {}",
                    t[i],
                    err[i - 1],
                    err[i]
                );
            } else {
                assert!(
                    err[i - 1] < off_err + margin && err[i] < off_err + margin,
                    "switch off at t = {} with errors {} {}",
                    t[i],
                    err[i - 1],
                    err[i]
                );
            }
            switches.push((t[i], out[i] > 0.5));
        } else if out[i] > 0.5 {
            assert!(err[i] > off_err - margin, "relay on although the error is {} at t = {}", err[i], t[i]);
        } else {
            assert!(err[i] < on_err + margin, "relay off although the error is {} at t = {}", err[i], t[i]);
        }
    }
    assert!(switches.len() >= 8, "only {} relay switches", switches.len());
    assert!(!switches[0].1, "the first relay switch is the one off at 345 K");

    // state machine hand-over at 335 K
    let t_warm = tau * ((t_inf - t_amb) / (t_inf - t_lo)).ln();
    let i_mode = (1..t.len()).find(|&i| mode[i] != mode[i - 1]).expect("the state machine never switches");
    close(t[i_mode], t_warm, 0.2, "warm-up hand-over time");
    assert!(mode.iter().all(|&m| m == 1.0 || m == 2.0), "mode values");

    // first-order limit cycle
    let t_off1 = tau * ((t_inf - t_amb) / (t_inf - t_hi)).ln();
    close(switches[0].0, t_off1, 0.2, "first switch off");
    let t_on = tau * ((t_inf - t_lo) / (t_inf - t_hi)).ln();
    let t_of = tau * ((t_hi - t_amb) / (t_lo - t_amb)).ln();
    for w in switches.windows(2) {
        let dur = w[1].0 - w[0].0;
        let expected = if w[0].1 { t_on } else { t_of };
        close(dur, expected, 0.25, if w[0].1 { "on-time" } else { "off-time" });
    }

    // mean heater power over whole cycles (first switch off to the last switch off)
    let offs: Vec<f64> = switches.iter().filter(|s| !s.1).map(|s| s.0).collect();
    assert!(offs.len() >= 3);
    let (ta, tb) = (offs[0], offs[offs.len() - 1]);
    let sel: Vec<f64> =
        t.iter().zip(&cmd).filter(|(ti, _)| **ti >= ta - 1e-9 && **ti < tb - 1e-9).map(|(_, c)| *c).collect();
    let mean = sel.iter().sum::<f64>() / sel.len() as f64;
    assert_rel_close(mean, p_heat * t_on / (t_on + t_of), 0.015, "mean heater power over whole cycles");

    // indexed select: state 1 passes the full-power command, state 2 the relay power
    for i in 0..t.len() {
        let expected = if mode[i] == 1.0 { p_heat } else { p_heat * out[i] };
        close(cmd[i], expected, 1e-9, &format!("heater command at t = {}", t[i]));
    }
}
