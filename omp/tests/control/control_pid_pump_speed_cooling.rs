//! Example `ctl_pump_flow_cooling` (ctl_pid → Speed Motor → shaft-driven pump), checked against its closed form: steady
//! state of the coolant ring, T_plate = T_amb + Q/UA + Q/(ṁ·c_p) + Q/G with the pump losses added to the heat the radiator
//! rejects (ṁ·c_p = 5 L/min at 300 rad/s scaled with the speed, ρ = 1070 kg/m³, c_p = 3300 J/(kg·K), UA = 250 W/K,
//! G = 1/0.006 W/K, T_amb = 308.15 K, pump losses 20 W·(ω/300)³). At 2 kW the 65 °C (338.15 K) set-point fixes the pump
//! speed (≈ 205.1 rad/s, found by bisection on the closed form); at 0.6 kW the set-point would need 25 rad/s, below the
//! 60 rad/s minimum speed, so the pump idles at its minimum (the output sits at the limit, the integral term stays at
//! zero) and the plate settles on its open-loop temperature. Tolerances: 0.02 K on the set-point, 0.5 % on the speed,
//! flow and shaft speed, 0.1 K on the radiator temperature, 0.05 K on the idle plate temperature; the load step
//! overshoots by less than 5 K (without anti-windup: 89 °C).

use crate::common::*;

/// Plate temperature [K] of the pump example in steady state at module loss `q` [W] and pump speed `w` [rad/s].
fn plate_temp(q: f64, w: f64) -> f64 {
    // ṁ·c_p per rad/s: 5 L/min at 300 rad/s, ρ = 1070 kg/m³, c_p = 3300 J/(kg·K); UA of the radiator, 1/R of the
    // plate-to-coolant path, ambient air; pump losses (20 W at 300 rad/s, cubic in the speed) heat the coolant
    let (k, ua, g, t_amb) = (5.0 / 60000.0 * 1070.0 * 3300.0 / 300.0, 250.0, 1.0 / 0.006, 308.15);
    let q_all = q + 20.0 * (w / 300.0).powi(3);
    t_amb + q_all / ua + q_all / (k * w) + q / g
}

/// Pump speed [rad/s] that holds the plate at `t_sp` [K] at module loss `q` [W] (bisection, the temperature falls with the speed).
fn pump_speed_for(q: f64, t_sp: f64) -> f64 {
    let (mut lo, mut hi) = (20.0, 400.0);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if plate_temp(q, mid) > t_sp {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

#[test]
fn pump_speed_control_holds_the_plate_with_the_energy_balance_speed() {
    let res = run(&demo_id("ctl_pump_flow_cooling"), 0);
    let t_sp = 338.15;
    let w_ss = pump_speed_for(2000.0, t_sp);
    // end of the run: set-point held, pump speed and flow rate from the energy balance of the ring
    assert!(
        (last(&res, "ColdPlate", "temperature") - t_sp).abs() < 0.02,
        "plate {} K",
        last(&res, "ColdPlate", "temperature")
    );
    let w = last(&res, "PlatePID", "output");
    assert!(rel(w, w_ss) < 5e-3, "pump speed {w} rad/s vs {w_ss}");
    assert!(
        rel(last(&res, "Pump", "flow rate"), 5.0 * w_ss / 300.0) < 5e-3,
        "flow {} L/min",
        last(&res, "Pump", "flow rate")
    );
    assert!(
        rel(last(&res, "PumpShaft", "speed"), w_ss) < 5e-3,
        "shaft speed {} rad/s",
        last(&res, "PumpShaft", "speed")
    );
    // the radiator rejects Q plus the pump losses: T_rad = T_amb + (Q + P_pump)/UA
    let t_rad = 308.15 + (2000.0 + 20.0 * (w_ss / 300.0).powi(3)) / 250.0;
    assert!(
        (last(&res, "Radiator", "temperature") - t_rad).abs() < 0.1,
        "radiator {} K vs {t_rad}",
        last(&res, "Radiator", "temperature")
    );
    // light load: 0.6 kW would need 25 rad/s, below the 60 rad/s minimum: the pump idles, the plate sits at its open-loop temperature,
    // the output is at the limit and the integral term is held at zero
    let t = &res.time;
    let k = index_at_time(t, 1190.0);
    let temp = channel(&res, "ColdPlate", "temperature");
    let t_idle = plate_temp(600.0, 60.0);
    assert!((temp[k] - t_idle).abs() < 0.05, "idle plate {} K vs {t_idle}", temp[k]);
    assert!(pump_speed_for(600.0, t_sp) < 60.0);
    let out = channel(&res, "PlatePID", "output");
    let integ = channel(&res, "PlatePID", "integral term");
    assert!((out[k] - 60.0).abs() < 1e-9, "output {} rad/s", out[k]);
    assert!(
        integ[..=k].iter().all(|x| x.abs() < 1e-9),
        "the integrator must not wind up while the output is at the limit"
    );
    // limits hold all the time; the load step overshoots by a few kelvin only (without anti-windup: 89 °C)
    assert!(out.iter().all(|x| *x >= 60.0 - 1e-9 && *x <= 300.0 + 1e-9));
    let peak = temp.iter().cloned().fold(f64::MIN, f64::max);
    assert!(peak < t_sp + 5.0, "peak {peak} K");
}
