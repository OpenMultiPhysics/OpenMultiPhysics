//! Headline checks of the coupled industry examples:
//!  * wind turbine: the gust rings the drivetrain at the two-inertia frequency
//!    √(k·(J1 + J2')/(J1·J2'))/2π, J2' = J_gear + n²·J_HSS (within 3 %);
//!  * elevator hoist: at constant speed the motor torque is the static imbalance
//!    (m_car − m_cw)·g·r/N (within 3 %), and after the drive is disabled the holding brake carries it
//!    with zero motor current and no drift;
//!  * washing machine: at 1200 rpm the tub circles with the forced-response amplitude
//!    (m_u·e/M)·r²/√((1 − r²)² + (2ζr)²) with K = k + T/L (spring plus tension stiffness), within 2 %
//!    (above the mass-eccentricity limit m_u·e/M).

use crate::common::*;

fn at(r: &CaseResult, t: f64) -> usize {
    r.time.iter().position(|x| *x >= t - 1e-9).unwrap()
}

#[test]
fn industry_demos_mech() {
    // wind turbine drivetrain
    let r = run(&demo_id("app_wind_turbine"), 0);
    let tr = channel(&r, "LowSpeedShaft", "twist rate");
    let cross: Vec<f64> = (1..r.time.len())
        .filter(|&k| r.time[k] > 2.0 && r.time[k] < 2.4 && tr[k - 1] * tr[k] < 0.0)
        .map(|k| r.time[k - 1] + (r.time[k] - r.time[k - 1]) * (-tr[k - 1]) / (tr[k] - tr[k - 1]))
        .collect();
    assert!(cross.len() >= 9, "the gust does not ring the drivetrain ({} crossings)", cross.len());
    let f = 4.0 / (cross[8] - cross[0]);
    let (j1, j2) = (25.0f64, 0.1 + 36.0 * 0.05);
    let fx = (1e5 * (j1 + j2) / (j1 * j2)).sqrt() / (2.0 * std::f64::consts::PI);
    assert!(rel(f, fx) < 0.03, "drivetrain mode {f} Hz vs two-inertia {fx} Hz");

    // elevator hoist
    let r = run(&demo_id("app_elevator_hoist"), 0);
    let t = channel(&r, "Motor", "electromagnetic torque")[at(&r, 2.7)];
    let ts = 50.0 * 9.81 * 0.25 / 20.0;
    assert!(rel(t, ts) < 0.03, "motor torque at constant speed {t} N·m vs imbalance {ts} N·m");
    // brake hand-over: the drive is disabled at 5.6 s, the brake carries the imbalance with zero current
    let (k1, k2) = (at(&r, 5.7), at(&r, 6.2));
    let tb = channel(&r, "HoldingBrake", "transmitted torque")[k2].abs();
    let i = channel(&r, "Motor", "current amplitude")[k2];
    let z = channel(&r, "Car", "position z");
    assert!(rel(tb, ts) < 0.03 && i < 1e-2, "brake torque {tb} N·m (imbalance {ts}), motor current {i} A");
    assert!((z[k2] - z[k1]).abs() < 1e-4, "the car drifts by {} m on the brake", z[k2] - z[k1]);

    // washing machine spin cycle
    let r = run(&demo_id("app_washing_machine"), 0);
    let x = channel(&r, "Tub", "position x");
    let k0 = at(&r, 14.0); // 1200 rpm is reached at 12.2 s
    let amp = 0.5
        * (x[k0..].iter().cloned().fold(f64::NEG_INFINITY, f64::max)
            - x[k0..].iter().cloned().fold(f64::INFINITY, f64::min));
    let (m, mu, e) = (43.0f64, 1.5, 0.18);
    let kx = 14_400.0 + m * 9.81 / std::f64::consts::SQRT_2 / (0.25 * std::f64::consts::SQRT_2); // spring + tension (geometric) stiffness
    let wn = (kx / m).sqrt();
    let zeta = 195.0 / (2.0 * m * wn);
    let rr = 1200.0 * std::f64::consts::PI / 30.0 / wn;
    let forced = mu * e / m * rr * rr / ((1.0 - rr * rr).powi(2) + (2.0 * zeta * rr).powi(2)).sqrt();
    assert!(
        amp > mu * e / m && rel(amp, forced) < 0.02,
        "tub amplitude {amp} m vs forced response {forced} m (limit {})",
        mu * e / m
    );
}
