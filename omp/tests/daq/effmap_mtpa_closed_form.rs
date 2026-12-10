//! PMSM efficiency-map study against independent closed-form dq formulas (amplitude-invariant model,
//! $T = 1.5\,p\,(\psi_f i_q + (L_d - L_q) i_d i_q)$):
//! maximizing $T$ at fixed current amplitude $I_s$ yields
//! $2(L_d - L_q) i_d^2 + \psi_f i_d - (L_d - L_q) I_s^2 = 0$, whose physical root ($i_d \to 0$ as
//! $L_d \to L_q$) is $i_d = (-\psi_f + \sqrt{\psi_f^2 + 8 (L_d - L_q)^2 I_s^2}) / (4 (L_d - L_q))$
//! (negative for IPM $L_q > L_d$).
//! Tolerances match the `MotorDrive` three-level refined $i_d$ scan resolution
//! ($\Delta i_d = 2 I_{\max} / (361 \cdot 1000) \approx 2.22\times 10^{-3}\text{ A}$ for
//! `solve_point`, and $\Delta i_d = 2 I_{\max} / 180 \approx 4.44\text{ A}$ for `torque_envelope`).

use omp::studies::effmap::*;

const PP: f64 = 4.0;
const RS: f64 = 0.015;
const LD: f64 = 0.2e-3;
const LQ: f64 = 0.6e-3;
const PSIF: f64 = 0.095;
const RPM: f64 = std::f64::consts::TAU / 60.0;

/// Independent closed-form MTPA d-axis current from dT/d(i_d) = 0 at fixed I_s.
fn closed_form_mtpa_id(psif: f64, ld: f64, lq: f64, i_s: f64) -> f64 {
    let dl = ld - lq;
    (-psif + (psif * psif + 8.0 * dl * dl * i_s * i_s).sqrt()) / (4.0 * dl)
}

fn drive_with_rs(rs: f64) -> MotorDrive {
    MotorDrive::new(
        PmsmSpec::linear(PP, rs, LD, LQ, PSIF),
        DriveLimits { vdc: 400.0, k_u: 0.95, svpwm: true, i_max: 400.0 },
    )
}

fn drive() -> MotorDrive {
    drive_with_rs(RS)
}

#[test]
fn mtpa_angle_torque_and_base_speed_match_closed_forms() {
    // 1. Library closed form matches independent quadratic root to machine precision and maximizes torque.
    for i in [50.0_f64, 150.0, 400.0] {
        let id_ref = closed_form_mtpa_id(PSIF, LD, LQ, i);
        let iq_ref = (i * i - id_ref * id_ref).sqrt();
        let (id_lib, iq_lib) = mtpa_dq(PSIF, LD, LQ, i);
        assert!(
            (id_lib - id_ref).abs() < 1e-12 * i && (iq_lib - iq_ref).abs() < 1e-12 * i,
            "i={i}: mtpa_dq ({id_lib}, {iq_lib}) vs closed form ({id_ref}, {iq_ref})"
        );
        let g = mtpa_current_angle(PSIF, LD, LQ, i);
        let g_ref = (-id_ref).atan2(iq_ref);
        assert!((g - g_ref).abs() < 1e-12, "i={i}: angle {g} vs {g_ref}");
        let t = |a: f64| torque_dq(PP, PSIF, LD, LQ, -i * a.sin(), i * a.cos());
        let best = (0..=9000)
            .map(|k| t(k as f64 / 9000.0 * std::f64::consts::FRAC_PI_2))
            .fold(f64::MIN, f64::max);
        assert!(t(g) >= best * (1.0 - 1e-6), "i = {i}: closed form {} < scan {best}", t(g));
    }

    // 2. Operating-point solver matches the closed-form MTPA vector at low speed within grid resolution
    //    (half-grid step delta_id / 2 = 1.11e-3 A -> <= 2e-5 relative on i_d, <= 5e-4 deg on angle).
    let d = drive();
    let t_req = 100.0;
    let p = d.solve_point(t_req, 10.0 * RPM).expect("100 N·m at 10 rpm is feasible");
    assert!((p.t_em - t_req).abs() < 1e-6 * t_req, "torque {}", p.t_em);
    assert_eq!(p.regime, 0, "MTPA regime at low speed");
    let id_at_i = closed_form_mtpa_id(PSIF, LD, LQ, p.i_amp);
    let iq_at_i = (p.i_amp * p.i_amp - id_at_i * id_at_i).sqrt();
    let angle = (-p.id).atan2(p.iq);
    let want = (-id_at_i).atan2(iq_at_i);
    assert!(
        (angle - want).abs() < 5e-3_f64.to_radians(),
        "MTPA angle {:.6} deg vs closed form {:.6} deg (limit 0.005 deg)",
        angle.to_degrees(),
        want.to_degrees()
    );
    assert!(p.id < 0.0, "reluctance torque needs i_d < 0 (L_q > L_d)");

    let (id_c, iq_c) = mtpa_for_torque(PP, PSIF, LD, LQ, t_req, 400.0).unwrap();
    assert!(
        (p.iq - iq_c).abs() / iq_c < 1e-4 && (p.id - id_c).abs() / id_c.abs() < 1e-4,
        "solver ({:.6}, {:.6}) A vs closed form ({id_c:.6}, {iq_c:.6}) A (limit 0.01%)",
        p.id,
        p.iq
    );

    // Copper loss at the MTPA minimum is stationary in i_d (error O((delta_id/I)^2) ~ 1e-9): limit 1e-5.
    let i_mtpa = id_c.hypot(iq_c);
    let pcu = 1.5 * RS * i_mtpa * i_mtpa;
    assert!(
        (p.p_cu - pcu).abs() / pcu < 1e-5,
        "P_Cu = {:.6} W vs closed-form MTPA {pcu:.6} W (limit 0.001%)",
        p.p_cu
    );

    // Peak torque at the current limit: extreme_torque scans 180 i_d points (quadratic near peak -> ~2.5e-5).
    let (_, t_peak) = d.torque_envelope(10.0 * RPM);
    let id400 = closed_form_mtpa_id(PSIF, LD, LQ, 400.0);
    let iq400 = (400.0_f64 * 400.0 - id400 * id400).sqrt();
    let t_closed = torque_dq(PP, PSIF, LD, LQ, id400, iq400);
    assert!(
        (t_peak - t_closed).abs() < 2e-4 * t_closed,
        "peak torque {t_peak:.5} vs {t_closed:.5} N·m (limit 0.02%)"
    );

    // Exact base speed where the MTPA peak reaches V_max: verify regime transitions from MTPA (0)
    // to field weakening (1) within ±0.2% of w_closed, and verify numerical base_speed().
    let v_max = d.limits.v_max();
    let w_closed = base_speed_mtpa(PP, RS, PSIF, LD, LQ, 400.0, v_max);
    let p_below = d
        .solve_point(0.999 * t_closed, w_closed * (1.0 - 2e-3))
        .expect("0.999 * T_peak at 0.998 * w_base is feasible");
    let p_above = d
        .solve_point(0.999 * t_closed, w_closed * (1.0 + 2e-3))
        .expect("0.999 * T_peak at 1.002 * w_base is feasible in FW");
    assert_eq!(p_below.regime, 0, "expected MTPA (regime 0) at 0.998 * w_base");
    assert_eq!(p_above.regime, 1, "expected field weakening (regime 1) at 1.002 * w_base");

    // Note: MotorDrive::base_speed locates the 1e-4 relative torque drop; because dT/d(gamma) = 0
    // at the MTPA peak, a 1e-4 torque drop sits ~+0.34% above the exact voltage-limit knee w_closed.
    let w_num = d.base_speed(1200.0);
    assert!(
        w_num >= w_closed && (w_num - w_closed) < 5e-3 * w_closed,
        "base speed {:.2} rpm vs closed form {:.2} rpm",
        w_num / RPM,
        w_closed / RPM
    );

    // Sanity of scale: psi_f / L_d > I_max (finite speed range), base speed ~2532 rpm.
    assert!(characteristic_current(PSIF, LD) > 400.0);
    assert!(w_closed / RPM > 2000.0 && w_closed / RPM < 3200.0, "{} rpm", w_closed / RPM);
}

#[test]
fn efficiency_map_is_consistent() {
    let d = drive();
    let map = compute_map(&d, &EffMapSettings { speed_max_rpm: 9000.0, n_speed: 19, n_torque: 21 }).expect("map");
    assert!(map.peak_efficiency > 0.9 && map.peak_efficiency < 1.0, "peak efficiency {}", map.peak_efficiency);

    // Field weakening: torque envelope falls beyond base speed.
    let (_, t_low) = map.envelope_at(500.0 * RPM);
    let (_, t_high) = map.envelope_at(8000.0 * RPM);
    assert!(t_high < 0.5 * t_low, "{t_high} vs {t_low}");

    // Exact motoring/generating symmetry at R_s = 0:
    // |v|^2 = R_s^2 I^2 + w_e^2 |psi|^2 + 2 w_e R_s T_e / (1.5 p).
    // When R_s = 0, the torque cross-term vanishes identically, so T_min == -T_max.
    let d_lossless = drive_with_rs(0.0);
    let (tmin_0, tmax_0) = d_lossless.torque_envelope(3000.0 * RPM);
    assert!(
        (tmin_0 + tmax_0).abs() < 1e-4 * tmax_0,
        "lossless R_s = 0 envelope must be symmetric: tmin={tmin_0:.5}, tmax={tmax_0:.5}"
    );
    let map_0 = compute_map(&d_lossless, &EffMapSettings { speed_max_rpm: 9000.0, n_speed: 19, n_torque: 21 })
        .expect("lossless map");
    let (tmin_m0, tmax_m0) = map_0.envelope_at(3000.0 * RPM);
    assert!(
        (tmin_m0 + tmax_m0).abs() < 1e-4 * tmax_m0,
        "lossless map envelope at 3000 rpm must be symmetric: tmin={tmin_m0:.5}, tmax={tmax_m0:.5}"
    );

    // Resistive asymmetry at R_s = 0.015 Ohm:
    // For R_s > 0 in field weakening (3000 rpm > base speed ~2532 rpm), the cross-term
    // 2 w_e R_s T_e / (1.5 p) adds to |v|^2 in motoring (T_e > 0) and subtracts in generating
    // (T_e < 0), enlarging the generating torque envelope: exact analytic +2.054%, discrete
    // n=180 envelope +2.146% (0.09% kink discretization).
    let (tmin_r, tmax_r) = map.envelope_at(3000.0 * RPM);
    let (tmin_dir, tmax_dir) = d.torque_envelope(3000.0 * RPM);
    assert!((tmin_r - tmin_dir).abs() < 1e-4 * tmax_dir && (tmax_r - tmax_dir).abs() < 1e-4 * tmax_dir);
    let asym = (-tmin_r - tmax_r) / tmax_r;
    assert!(
        asym > 0.018 && asym < 0.025,
        "expected resistive generating boost (+1.8%..+2.5%, exact +2.054%) at R_s={RS} Ohm, 3000 rpm; got {:.3}% (tmin={tmin_r:.3}, tmax={tmax_r:.3})",
        100.0 * asym
    );

    // Power balance of a motoring point: P_in = P_out + P_loss.
    let p = d.operating_point(120.0, 3000.0 * RPM).expect("point");
    assert!((p.p_in - (p.p_out + p.loss_w)).abs() < 1e-6 * p.p_in, "{} vs {}", p.p_in, p.p_out + p.loss_w);
    assert!(p.v_amp <= d.limits.v_max() * (1.0 + 1e-6));

    // Tables for lookup export.
    let tabs = map.to_tables("m").unwrap();
    assert!(tabs.iter().any(|t| t.name == "m_eta") && tabs.iter().any(|t| t.name == "m_t_max"));
}
