//! PMSM efficiency-map study against the closed-form dq formulas (amplitude-invariant model, T = 1.5·p·(ψ_f·i_q + (L_d − L_q)·i_d·i_q)):
//! the MTPA angle, the maximum torque at the current limit, the base speed at the voltage limit and the lossless
//! power balance of the map.

use omp::studies::effmap::*;

const PP: f64 = 4.0;
const RS: f64 = 0.015;
const LD: f64 = 0.2e-3;
const LQ: f64 = 0.6e-3;
const PSIF: f64 = 0.095;
const RPM: f64 = std::f64::consts::TAU / 60.0;

fn drive() -> MotorDrive {
    MotorDrive::new(PmsmSpec::linear(PP, RS, LD, LQ, PSIF), DriveLimits { vdc: 400.0, k_u: 0.95, svpwm: true, i_max: 400.0 })
}

#[test]
fn mtpa_angle_torque_and_base_speed_match_closed_forms() {
    // the closed form really maximizes the torque per ampere (brute-force scan of the angle)
    for i in [50.0, 150.0, 400.0] {
        let g = mtpa_current_angle(PSIF, LD, LQ, i);
        let t = |a: f64| torque_dq(PP, PSIF, LD, LQ, -i * a.sin(), i * a.cos());
        let best = (0..=9000).map(|k| t(k as f64 / 9000.0 * std::f64::consts::FRAC_PI_2)).fold(f64::MIN, f64::max);
        assert!(t(g) >= best * (1.0 - 1e-6), "i = {i}: closed form {} < scan {best}", t(g));
    }
    // the solver of the study finds the same current vector at low speed (voltage far from the limit)
    let d = drive();
    let t_req = 100.0;
    let p = d.solve_point(t_req, 10.0 * RPM).expect("100 N·m at 10 rpm is feasible");
    assert!((p.t_em - t_req).abs() < 1e-3 * t_req, "torque {}", p.t_em);
    assert_eq!(p.regime, 0, "MTPA regime at low speed");
    let angle = (-p.id).atan2(p.iq);
    let want = mtpa_current_angle(PSIF, LD, LQ, p.i_amp);
    assert!((angle - want).abs() < 1.0_f64.to_radians(), "angle {} deg, closed form {} deg", angle.to_degrees(), want.to_degrees());
    assert!(p.id < 0.0, "reluctance torque needs i_d < 0 (L_q > L_d)");
    let (id_c, iq_c) = mtpa_for_torque(PP, PSIF, LD, LQ, t_req, 400.0).unwrap();
    assert!((p.iq - iq_c).abs() / iq_c < 0.02 && (p.id - id_c).abs() < 0.03 * id_c.abs().max(10.0), "solver ({}, {}) A vs closed form ({id_c}, {iq_c}) A", p.id, p.iq);
    // copper loss at the optimum: 1.5·R_s·i² of the MTPA vector
    let i_mtpa = id_c.hypot(iq_c);
    let pcu = 1.5 * RS * i_mtpa * i_mtpa;
    assert!(p.p_cu <= pcu * 1.003 && p.p_cu >= pcu * 0.995, "p_cu {} vs MTPA {pcu}", p.p_cu);

    // peak torque at the current limit and base speed at the voltage limit
    let (_, t_peak) = d.torque_envelope(10.0 * RPM);
    let (id400, iq400) = mtpa_dq(PSIF, LD, LQ, 400.0);
    let t_closed = torque_dq(PP, PSIF, LD, LQ, id400, iq400);
    assert!((t_peak - t_closed).abs() < 0.01 * t_closed, "peak torque {t_peak} vs {t_closed}");
    let v_max = d.limits.v_max();
    let w_closed = base_speed_mtpa(PP, RS, PSIF, LD, LQ, 400.0, v_max);
    let w_num = d.base_speed(1200.0);
    assert!((w_num - w_closed).abs() < 0.02 * w_closed, "base speed {} rpm vs closed form {} rpm", w_num / RPM, w_closed / RPM);
    // sanity of the scale: ψ_f/L_d is above the current limit (finite speed range), base speed of order 2500 rpm
    assert!(characteristic_current(PSIF, LD) > 400.0);
    assert!(w_closed / RPM > 2000.0 && w_closed / RPM < 3200.0, "{} rpm", w_closed / RPM);
}

#[test]
fn efficiency_map_is_consistent() {
    let d = drive();
    let map = compute_map(&d, &EffMapSettings { speed_max_rpm: 9000.0, n_speed: 19, n_torque: 21 }).expect("map");
    assert!(map.peak_efficiency > 0.9 && map.peak_efficiency < 1.0, "peak efficiency {}", map.peak_efficiency);
    // field weakening: the torque envelope falls beyond the base speed, power stays near-constant
    let (_, t_low) = map.envelope_at(500.0 * RPM);
    let (_, t_high) = map.envelope_at(8000.0 * RPM);
    assert!(t_high < 0.5 * t_low, "{t_high} vs {t_low}");
    // the envelope is symmetric for a PMSM at zero friction (generating mirrors motoring)
    let (tmin, tmax) = map.envelope_at(3000.0 * RPM);
    assert!((tmin + tmax).abs() < 0.05 * tmax, "{tmin} {tmax}");
    // power balance of a motoring point: p_in = p_out + loss
    let p = d.operating_point(120.0, 3000.0 * RPM).expect("point");
    assert!((p.p_in - (p.p_out + p.loss_w)).abs() < 1e-6 * p.p_in, "{} vs {}", p.p_in, p.p_out + p.loss_w);
    assert!(p.v_amp <= d.limits.v_max() * (1.0 + 1e-6));
    // tables for the E1 lookup export
    let tabs = map.to_tables("m").unwrap();
    assert!(tabs.iter().any(|t| t.name == "m_eta") && tabs.iter().any(|t| t.name == "m_t_max"));
}
