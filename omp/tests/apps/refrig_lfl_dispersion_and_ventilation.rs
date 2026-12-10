//! 0D flammable refrigerant leak-to-LFL concentration and ventilation decay analytic checks,
//! floor-layer stratification factors, and charge-limit screening for A3/A2L/B2L refrigerants.

use omp::attest::{checks::Status, DISCLAIMER};
use omp::refrig::safety::{lookup_refrigerant, sample_leak_trajectory, screen_leak_scenario, LeakScenario};

#[test]
fn r290_0d_leak_concentration_and_ventilation_decay_exact() {
    // 0.20 kg R-290 leaked over 240 s into a 30 m³ room (12 m² x 2.5 m) at 2.0 ACH, explicit k_strat = 1.5
    let mut sc = LeakScenario::r290_utility_room(0.20, 12.0, 2.0);
    sc.stratification_override = Some(1.5);

    let v = 30.0_f64;
    let lam = 2.0 / 3600.0;
    let t_leak = 240.0;
    let mdot = 0.20 / t_leak;

    // Mid-release analytic check (t = 120 s)
    let c_mid = sc.well_mixed_conc_at(120.0);
    let exact_mid = (mdot / (lam * v)) * (1.0 - (-lam * 120.0).exp());
    assert!((c_mid - exact_mid).abs() < 1e-12, "t=120 s: {c_mid} vs {exact_mid}");

    // Peak at end of release (t = 240 s)
    let c_peak = sc.well_mixed_conc_at(t_leak);
    let exact_peak = (mdot / (lam * v)) * (1.0 - (-lam * t_leak).exp());
    assert!((c_peak - exact_peak).abs() < 1e-12, "peak: {c_peak} vs {exact_peak}");

    // Post-release exponential decay check (t = 1200 s)
    let c_post = sc.well_mixed_conc_at(1200.0);
    let exact_post = exact_peak * (-lam * (1200.0 - t_leak)).exp();
    assert!((c_post - exact_post).abs() < 1e-12, "t=1200 s: {c_post} vs {exact_post}");

    // Stratified local concentration & screening result
    let res = screen_leak_scenario(&sc);
    assert!((res.peak_local_kg_m3 - 1.5 * exact_peak).abs() < 1e-12);
    let c_safe = 0.25 * sc.refrigerant.lfl_kg_per_m3;
    let expected_decay = if res.peak_local_kg_m3 > c_safe {
        Some((res.peak_local_kg_m3 / c_safe).ln() / lam)
    } else {
        Some(0.0)
    };
    assert!(
        (res.decay_time_to_safe_s.unwrap() - expected_decay.unwrap()).abs() < 1e-9,
        "decay time {:?} vs {:?}",
        res.decay_time_to_safe_s,
        expected_decay
    );
    assert_eq!(res.disclaimer, DISCLAIMER);

    // Trajectory sampling matches closed form
    let traj = sample_leak_trajectory(&sc, 60.0, 600.0);
    assert_eq!(traj.len(), 11);
    assert!((traj[4].1 - exact_peak).abs() < 1e-12);
}

#[test]
fn unventilated_room_limit_and_buoyancy_stratification() {
    // Unventilated room (ACH = 0): exact dilution C_peak = m / V
    let mut sc0 = LeakScenario::r290_utility_room(0.15, 10.0, 0.0);
    sc0.room_height_m = 2.5;
    sc0.stratification_override = Some(1.0);
    let c_peak = sc0.well_mixed_conc_at(sc0.leak_duration_s);
    assert!((c_peak - 0.15 / 25.0).abs() < 1e-12);
    // Still holds after release since ACH = 0
    assert!((sc0.well_mixed_conc_at(1000.0) - c_peak).abs() < 1e-12);

    // Screening status check: 0.15 kg in 25 m³ -> 0.006 kg/m³ = 15.8% of LFL (0.038) -> Meets 25% criterion
    let r_ok = screen_leak_scenario(&sc0);
    assert_eq!(r_ok.status, Status::Meets);

    // Oversized charge (0.50 kg in 25 m³ -> 52.6% LFL > 25% limit) -> Outside criterion, no decay at ACH = 0
    sc0.charge_released_kg = 0.50;
    let r_bad = screen_leak_scenario(&sc0);
    assert_eq!(r_bad.status, Status::Outside);
    assert!(r_bad.decay_time_to_safe_s.is_none());

    // Heavier-than-air R-290 stratifies near floor (k > 1); lighter-than-air R-717 has floor factor 1.0
    let sc_r290 = LeakScenario::r290_utility_room(0.15, 12.0, 0.5);
    assert!(sc_r290.stratification_factor() > 1.0);

    let r717 = lookup_refrigerant("R-717").expect("R-717 spec");
    assert!(!r717.heavier_than_air());
    let mut sc_r717 = sc_r290.clone();
    sc_r717.refrigerant = r717;
    assert!((sc_r717.stratification_factor() - 1.0).abs() < 1e-12);

    // Built-in lookup covers R-32, R-454B, R-1234yf, R-600a
    for id in ["R-290", "R-600a", "R-32", "R-454B", "R-1234yf", "R-717"] {
        assert!(lookup_refrigerant(id).is_some(), "missing safety spec for {id}");
    }
}
