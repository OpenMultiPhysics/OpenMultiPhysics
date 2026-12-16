//! Centrifugal pump on a Chrono shaft (example `hyd_pump_shaft_motor_torque_affinity_cases`): a speed motor turns the
//! pump shaft at 2400, 3000 and 3600 rpm (cases) while the pump delivers water through a 10 mm orifice (C_d = 0.7).
//!
//! References (pump handbooks, affinity laws and the hydraulic power definition):
//! * Operating point: ρ g H0 s² (1 − (Q/(Q_max s))²) = ρ Q²/(2 (C_d A)²) with s = n/n_rated gives
//!   Q² = g H0 s² / (1/(2 (C_d A)²) + g H0/Q_max²), independent of the density. Tolerance 0.5 % (the quasi-steady
//!   solver and the table water of the orifice).
//! * Efficiency η = η_peak (2x − x²), x = Q/(s Q_bep) (component description); hydraulic power P_h = Δp·Q with the
//!   channel 'pressure rise', the density behind it Δp/(g H) = 996 … 999 kg/m³ for water at 20 °C (0.3 %), shaft power
//!   P = P_h/η (0.2 %), electrical power P/η_motor (0.2 %).
//! * The load torque of the shaft is P/ω with ω = 2π n/60 (0.2 %), and the speed motor that holds the shaft supplies
//!   the same torque and power (0.2 %: the torque is exchanged once per 10 ms step at constant speed).
//! * Affinity laws along the fixed system curve: Q ∝ s, H ∝ s², P ∝ s³, torque ∝ s², η unchanged (0.3 %, the water
//!   warms by 0.02 K so its properties are constant to 10⁻⁴).

use crate::common::*;

const G: f64 = 9.80665;

struct Point {
    s: f64,
    q: f64,    // L/min
    head: f64, // m
    p_shaft: f64,
    torque: f64,
}

#[test]
fn pump_on_a_shaft_loads_it_with_power_over_speed_and_follows_the_affinity_laws() {
    let p = demo_id("hyd_pump_shaft_motor_torque_affinity_cases");
    let cda = 0.7 * std::f64::consts::PI / 4.0 * 0.01_f64.powi(2);
    let (h0, qmax, q_bep, eta_pk, eta_motor) = (20.0, 90.0 / 60000.0, 60.0 / 60000.0, 0.65, 0.9);
    let mut pts: Vec<Point> = vec![];
    for (case, rpm) in [2400.0, 3000.0, 3600.0].into_iter().enumerate() {
        let r = run(&p, case);
        let s = rpm / 3000.0;
        let w = rpm * std::f64::consts::PI / 30.0;
        assert!(rel(last(&r, "Pump", "speed"), rpm) < 1e-3, "{rpm} rpm: pump speed {} rpm", last(&r, "Pump", "speed"));
        // operating point from the intersection of the head curve and the orifice
        let q2 = G * h0 * s * s / (1.0 / (2.0 * cda * cda) + G * h0 / (qmax * qmax));
        let q = q2.sqrt();
        let head_ref = h0 * s * s * (1.0 - q2 / (qmax * qmax * s * s));
        let (q_m, head, dp) =
            (last(&r, "Pump", "flow") / 60000.0, last(&r, "Pump", "head"), last(&r, "Pump", "pressure rise"));
        assert!(rel(q_m, q) < 5e-3, "{rpm} rpm: flow {} L/min vs {} L/min", q_m * 60000.0, q * 60000.0);
        assert!(rel(head, head_ref) < 5e-3, "{rpm} rpm: head {head} m vs {head_ref} m");
        let rho = dp / (G * head);
        assert!(
            (rho - 998.2).abs() < 0.5,
            "{rpm} rpm: liquid density behind the pressure rise {rho} kg/m³ (expected 998.2 ± 0.5)"
        );
        // efficiency island, hydraulic, shaft and electrical power
        let x = q_m / (s * q_bep);
        let eta_ref = eta_pk * (2.0 * x - x * x);
        let eta = last(&r, "Pump", "efficiency");
        assert!(rel(eta, eta_ref) < 2e-3, "{rpm} rpm: efficiency {eta} vs {eta_ref} (x = {x})");
        let p_h = dp * q_m;
        assert!(
            rel(last(&r, "Pump", "hydraulic power"), p_h) < 2e-3,
            "{rpm} rpm: hydraulic power {} W vs dp Q = {p_h} W",
            last(&r, "Pump", "hydraulic power")
        );
        let p_shaft = last(&r, "Pump", "shaft power");
        assert!(rel(p_shaft, p_h / eta) < 2e-3, "{rpm} rpm: shaft power {p_shaft} W vs P_h/eta = {} W", p_h / eta);
        assert!(
            rel(last(&r, "Pump", "electrical power"), p_shaft / eta_motor) < 2e-3,
            "{rpm} rpm: electrical power {} W",
            last(&r, "Pump", "electrical power")
        );
        // the pump loads the shaft with P/omega; the speed motor supplies the same torque and power
        let tq = last(&r, "Pump", "torque");
        assert!(
            tq > 0.0 && rel(tq * w, p_shaft) < 2e-3,
            "{rpm} rpm: torque {tq} N·m x omega = {} W vs shaft power {p_shaft} W",
            tq * w
        );
        let (tq_motor, pw_motor) = (last(&r, "Motor", "motor torque"), last(&r, "Motor", "power"));
        assert!(
            rel(tq_motor, tq) < 1e-3,
            "{rpm} rpm: motor torque {tq_motor} N·m vs pump torque {tq} N·m (action = reaction)"
        );
        assert!(rel(pw_motor, p_shaft) < 1e-3, "{rpm} rpm: motor power {pw_motor} W vs shaft power {p_shaft} W");
        pts.push(Point { s, q: q_m * 60000.0, head, p_shaft, torque: tq });
    }
    // affinity laws relative to the rated case
    let r0 = &pts[1];
    for pt in &pts {
        let k = pt.s;
        assert!(rel(pt.q / r0.q, k) < 3e-3, "s = {k}: flow ratio {}", pt.q / r0.q);
        assert!(rel(pt.head / r0.head, k * k) < 3e-3, "s = {k}: head ratio {} vs s² = {}", pt.head / r0.head, k * k);
        assert!(
            rel(pt.p_shaft / r0.p_shaft, k.powi(3)) < 3e-3,
            "s = {k}: shaft power ratio {} vs s³ = {}",
            pt.p_shaft / r0.p_shaft,
            k.powi(3)
        );
        assert!(
            rel(pt.torque / r0.torque, k * k) < 3e-3,
            "s = {k}: torque ratio {} vs s² = {}",
            pt.torque / r0.torque,
            k * k
        );
    }
}
