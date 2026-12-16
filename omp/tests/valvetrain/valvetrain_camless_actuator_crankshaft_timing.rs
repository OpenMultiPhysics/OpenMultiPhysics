//! Camless actuator timing read from a crankshaft: the 'timing' interface wired to a Chrono shaft.
//!
//! Two identical electro-hydraulic actuators (150 mm² piston, 25 bar supply, 5 bar return, linear 100 N + 30 N/mm
//! spring) open their supply spool at 20° and their drain at 400° of a 720° cycle. Actuator A reads the cycle angle from
//! a Chrono crankshaft that a speed motor turns at 1500, 3000 or 4500 rpm; actuator B reads it from the equivalent speed
//! function (angle0 = 0, same rpm). Because the crank angle is ω·t and both start at 0°:
//! * the shaft angle is ω·t (the motor holds the speed, 0.5 %);
//! * nothing opens before the supply command: the lift of both valves stays below 0.01 mm until the command angle of 20°
//!   (t = 20°/(6·rpm)), the hydraulic force cannot act earlier;
//! * the shaft-timed valve follows the function-timed one (the same command times, the shaft-based angle is read at the
//!   start of each step): the lifts differ by less than 3 % of the peak lift at every output, and the first rise
//!   (0.05 mm) differs by less than 0.3 ms;
//! * at 1500 rpm the window (380° = 42 ms) is long enough for the piston force (25 − 5)·10⁵ Pa × 150 mm² = 300 N to
//!   balance the spring, so the held lift is (300 − 100)/30 = 6.667 mm (3 %, read 2 ms before the drain command, with
//!   a damping ratio of 0.3 of the valve on its spring the oscillation has decayed over the window);
//! * after the drain command (400°) the spring closes the valve before the next cycle opens at 740°: at 700°
//!   (end of the first cycle's drain window) the lift is below 0.05 mm at 1500 and 3000 rpm (drain window ≥ 17.8 ms,
//!   exceeding the ~16 ms closing + snubber time) and below 0.35 mm (> 94 % closed while hydraulic snubbing acts below
//!   1.5 mm) at 4500 rpm (drain window 11.9 ms).

use crate::common::*;

#[test]
fn shaft_timed_actuator_follows_the_crank_angle_like_the_speed_function() {
    let p = demo_id("vt_camless_actuator_crankshaft_timing");
    for (case, rpm) in [(0usize, 1500.0), (1, 3000.0), (2, 4500.0)] {
        let r = run(&p, case);
        let w = rpm * std::f64::consts::PI / 30.0;
        let ang = channel(&r, "Crankshaft", "angle");
        let la = channel(&r, "Valve A", "lift");
        let lb = channel(&r, "Valve B", "lift");
        assert!(la.len() > 500 && la.len() == lb.len() && la.len() == ang.len(), "{rpm} rpm: {} samples", la.len());
        let t_on = 20.0 / (6.0 * rpm);
        let t_off = 400.0 / (6.0 * rpm);
        for k in 0..la.len() {
            assert!(
                rel(ang[k], w * r.time[k]) < 1e-3 || (ang[k] - w * r.time[k]).abs() < 1e-3,
                "{rpm} rpm, t = {}: shaft angle {} rad vs ω t = {}",
                r.time[k],
                ang[k],
                w * r.time[k]
            );
            if r.time[k] < 0.95 * t_on {
                assert!(
                    la[k].abs() < 0.01 && lb[k].abs() < 0.01,
                    "{rpm} rpm, t = {} s before the supply command ({t_on} s): lifts {} / {} mm",
                    r.time[k],
                    la[k],
                    lb[k]
                );
            }
        }
        let peak = la.iter().chain(lb.iter()).cloned().fold(f64::MIN, f64::max);
        assert!(peak > 1.0, "{rpm} rpm: the valve barely opens ({peak} mm)");
        for k in 0..la.len() {
            assert!(
                (la[k] - lb[k]).abs() < 0.03 * peak,
                "{rpm} rpm, t = {}: shaft-timed lift {} mm vs speed-function-timed {} mm",
                r.time[k],
                la[k],
                lb[k]
            );
        }
        let first = |v: &[f64]| {
            (0..v.len())
                .find(|&k| v[k] > 0.05)
                .map(|k| r.time[k])
                .unwrap_or_else(|| panic!("{rpm} rpm: the valve never opens"))
        };
        let (ta, tb) = (first(&la), first(&lb));
        assert!(
            ta >= t_on * 0.95 && (ta - tb).abs() < 3e-4,
            "{rpm} rpm: first lift at {ta} s (shaft) and {tb} s (function), command at {t_on} s"
        );
        // closed near the end of the first cycle's drain window (700°, before the next cycle opens at 740°):
        // note that t_off + 25 ms overruns into cycle 2 at 3000 rpm (T_cycle = 40 ms) and 4500 rpm (26.7 ms).
        let t_close = 700.0 / (6.0 * rpm);
        let kc = (0..la.len()).find(|&k| r.time[k] >= t_close).expect("700 deg closing sample");
        let close_bound = if rpm <= 3000.0 { 0.05 } else { 0.35 };
        assert!(
            la[kc].abs() < close_bound && lb[kc].abs() < close_bound,
            "{rpm} rpm, t = {} (700 deg): lifts {} / {} mm after the drain command (bound {close_bound} mm)",
            r.time[kc],
            la[kc],
            lb[kc]
        );
        // held lift of the long window
        if case == 0 {
            let kh = (0..la.len())
                .min_by(|&a, &b| {
                    (r.time[a] - (t_off - 0.002)).abs().partial_cmp(&(r.time[b] - (t_off - 0.002)).abs()).unwrap()
                })
                .unwrap();
            let x_hold = (300.0 - 100.0) / 30.0;
            assert!(
                rel(la[kh], x_hold) < 0.02 && rel(lb[kh], x_hold) < 0.02,
                "t = {}: held lifts {} / {} mm vs (F − F_0)/k = {x_hold} mm",
                r.time[kh],
                la[kh],
                lb[kh]
            );
        }
    }
}
