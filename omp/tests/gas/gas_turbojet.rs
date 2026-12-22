//! Single-spool turbojet on a thrust stand: the starter spins the spool up, the fuel ramp lights the
//! engine and it accelerates to a steady speed with the compressor pressure ratio and thrust of a
//! small turbojet. The thrust stand spring measures the thrust independently of the nozzle model.
//!
//! The bands on spool speed, thrust, pressure ratio and turbine inlet temperature are plausibility (smoke) checks of a
//! small turbojet, not comparisons with a reference cycle. The independent checks are the steady spool speed, the mass
//! balance (nozzle flow = compressor flow + fuel) and the load-cell reading of the thrust (5 %).

use crate::common::*;

#[test]
fn turbojet_runs_up_to_a_steady_spool_speed() {
    let p = demo_id("gas_turbojet");
    let r = run(&p, 0);
    let t = &r.time;
    let rpm = channel(&r, "Spool", "speed (rpm)");
    let n = rpm.len();
    let final_rpm = rpm[n - 1];
    measure("spool_rpm", final_rpm, f64::NAN);
    assert!(final_rpm > 5e4 && final_rpm < 2e5, "final spool speed {final_rpm} rpm");
    // steady: the speed of the last 10 % of the run varies by less than 3 %
    let t_end = *t.last().unwrap();
    let tail: Vec<f64> = t.iter().zip(&rpm).filter(|(t, _)| **t > 0.9 * t_end).map(|(_, v)| *v).collect();
    let (lo, hi) = tail.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |a, v| (a.0.min(*v), a.1.max(*v)));
    assert!((hi - lo) / final_rpm < 0.03, "spool speed still changing: {lo} … {hi} rpm");
    // the engine runs on its own: the starter has been off for a long time
    assert!(last(&r, "Starter", "applied torque").abs() < 1e-9);
    let thrust = last(&r, "Nozzle", "thrust");
    measure("thrust", thrust, f64::NAN);
    assert!(thrust > 50.0 && thrust < 400.0, "thrust {thrust} N");
    let pr = last(&r, "Compressor", "pressure ratio");
    measure("pressure_ratio", pr, f64::NAN);
    assert!(pr > 1.5 && pr < 6.0, "compressor pressure ratio {pr}");
    let tit = last(&r, "Combustor", "temperature");
    measure("turbine_inlet_temperature", tit, f64::NAN);
    assert!(tit > 800.0 && tit < 1600.0, "turbine inlet temperature {tit} K");
    // mass conservation: nozzle flow = compressor air flow + injected CH4 fuel flow (0.004 kg/s)
    let (mc, mn) = (last(&r, "Compressor", "mass flow"), last(&r, "Nozzle", "mass flow"));
    assert!(
        rel(mn, mc + 0.004) < 0.01,
        "mass balance: nozzle {mn} kg/s vs compressor + fuel {} kg/s (mc = {mc})",
        mc + 0.004
    );
    // the load cell (spring 2·10⁴ N/m) reads the thrust
    let defl = last(&r, "LoadCell", "deflection");
    assert!(rel(defl * 2.0e4, thrust) < 0.05, "load cell {} N vs nozzle {thrust} N", defl * 2.0e4);
}
