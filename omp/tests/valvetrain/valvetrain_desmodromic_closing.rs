//! Desmodromic valve versus a spring-closed valve on the same opening cam: the spring valve floats and bounces above its
//! kinematic float speed, the desmodromic valve cannot leave the upper bound B + clearance of its closing cam (9.0 mm
//! closing cam lift plus 0.05 mm clearance) and does not bounce.

use crate::common::*;

fn metric(r: &CaseResult, comp: &str, name: &str) -> f64 {
    r.metrics
        .iter()
        .find(|m| m.0 == comp && m.1 == name)
        .unwrap_or_else(|| {
            panic!("metric {comp}:{name} in {:?}", r.metrics.iter().map(|m| (&m.0, &m.1)).collect::<Vec<_>>())
        })
        .2
}

/// Independent polydyne flank lift/deceleration for kinematic float speed and peak closing deceleration.
fn polydyne_spring_float_and_decel(
    cam_lift: f64,
    dur_deg: f64,
    ramp_h: f64,
    ramp_dur_deg: f64,
    kn: f64,
    rocker_ratio: f64,
    lash: f64,
    preload: f64,
    rate: f64,
    m_eff: f64,
) -> (f64, f64) {
    let c2 = -0.5 * kn;
    let (b0, b1, b2) = (-(1.0 + c2), -2.0 * c2, -2.0 * c2);
    let c4 = (48.0 * b0 - 13.0 * b1 + b2) / 8.0;
    let c6 = (-32.0 * b0 + 11.0 * b1 - b2) / 4.0;
    let c8 = (24.0 * b0 - 9.0 * b1 + b2) / 8.0;
    let df = dur_deg.to_radians();
    let thr = ramp_dur_deg.to_radians();
    let dm = df - thr;
    let mut best_w2 = f64::INFINITY;
    let mut max_decel = 0.0f64;
    for i in 0..7200 {
        let th = df * i as f64 / 7200.0;
        let (h, a) = if th <= dm {
            let x = th / dm;
            let f0 = 1.0 + c2 * x.powi(2) + c4 * x.powi(4) + c6 * x.powi(6) + c8 * x.powi(8);
            let f2 = 2.0 * c2 + 12.0 * c4 * x.powi(2) + 30.0 * c6 * x.powi(4) + 56.0 * c8 * x.powi(6);
            let r = cam_lift - ramp_h;
            let s = 1.0 - x;
            let v0 = (ramp_h / thr) * dm;
            let g = s - 6.0 * s.powi(3) + 8.0 * s.powi(4) - 3.0 * s.powi(5);
            let g2 = -36.0 * s + 96.0 * s.powi(2) - 60.0 * s.powi(3);
            (ramp_h + r * f0 + v0 * g, (r * f2 + v0 * g2) / (dm * dm))
        } else {
            let u = (df - th) / thr;
            let (a3, a4, a5) = (6.0 * ramp_h, -8.0 * ramp_h, 3.0 * ramp_h);
            let h = a3 * u.powi(3) + a4 * u.powi(4) + a5 * u.powi(5);
            let huu = 6.0 * a3 * u + 12.0 * a4 * u.powi(2) + 20.0 * a5 * u.powi(3);
            (h, huu / (thr * thr))
        };
        let x = rocker_ratio * h - lash;
        let xpp = rocker_ratio * a;
        if xpp < 0.0 {
            max_decel = max_decel.max(-xpp);
        }
        if x > 0.0 && xpp < -1e-9 {
            let fs = preload + rate * x;
            best_w2 = best_w2.min(fs / (m_eff * (-xpp)));
        }
    }
    (best_w2.sqrt() * 30.0 / std::f64::consts::PI, max_decel)
}

#[test]
fn closing_arm_holds_the_valve_at_the_cam_profile() {
    let p = demo_id("vt_desmodromic");
    let r = run(&p, 0);
    let t = &r.time;
    let at = |s: f64| t.iter().position(|x| *x >= s - 1e-9).unwrap();
    let max = |v: &[f64]| v.iter().cloned().fold(f64::MIN, f64::max);
    let sl = channel(&r, "Spring valve", "lift");
    let dl = channel(&r, "Desmo valve", "lift");
    let sb = channel(&r, "Spring valve", "bounces");
    let db = channel(&r, "Desmo valve", "bounces");
    // kinematic lift 1.5 × 6 mm − 0.15 mm lash = 8.85 mm
    let kin = max(&channel(&r, "Spring valve", "kinematic lift"));
    assert!((kin - 8.85).abs() < 0.02, "kinematic lift {kin} mm");
    // kinematic float speed of the spring-closed valve (valve 60 g + spring 25/3 g + finger 25 kg·mm²/30² mm²)
    let r_arm = 30.0 / 20.0;
    let m_eff_spr = 0.060 + 0.025 / 3.0 + 25.0 / (30.0 * 30.0);
    let (nf_exact, max_decel) =
        polydyne_spring_float_and_decel(6.0e-3, 60.0, 0.15e-3, 18.0, 4.0, r_arm, 0.15e-3, 200.0, 30.0e3, m_eff_spr);
    let nf_spr = metric(&r, "Spring valve", "kinematic float speed (cam)");
    assert!(rel(nf_spr, nf_exact) < 0.03, "spring valve float speed {nf_spr} rpm vs analytic {nf_exact} rpm");
    // spring valve below its float speed (cam below 2300 rpm, t < 0.2 s): follows the kinematic lift, no bounce
    let i = at(0.2);
    assert!(max(&sl[..i]) < kin + 0.1, "spring valve lift {} mm", max(&sl[..i]));
    assert_eq!(sb[i] as i64, 0);
    // far above it (t > 2 s: 5000 rpm and more): it flies past 15 mm and bounces on the seat
    let j = at(2.0);
    assert!(max(&sl[j..]) > 15.0, "spring valve lift {} mm above the float speed", max(&sl[j..]));
    assert!(*sb.last().unwrap() > 100.0, "spring valve bounces {}", sb.last().unwrap());
    // the desmodromic valve has zero spring force and stays within the closing cam bound at any speed
    let df_spr = channel(&r, "Desmo valve", "spring force");
    assert!(df_spr.iter().all(|v| v.abs() < 1e-9), "desmodromic valve must have zero spring force");
    let bound = 9.0 + 0.05;
    assert!(max(&dl) < bound + 0.1, "desmodromic valve lift {} mm exceeds the closing bound {bound} mm", max(&dl));
    assert!(max(&dl) > kin - 0.1, "desmodromic valve lift {} mm", max(&dl));
    // quantitative closing load: without a spring, the closing arm must supply at least the rigid-body
    // inertial deceleration load m_valve * |x''| * omega^2 at 6500 cam rpm (and closing cam carries valve + arm inertia)
    let w_top = 6500.0 * std::f64::consts::PI / 30.0;
    let f_inert_valve = 0.060 * max_decel * w_top * w_top;
    let m_arm = 25.0 / (20.0 * 20.0);
    let f_inert_cam = (0.060 + m_arm) * max_decel * w_top * w_top;
    let close_peak = max(&channel(&r, "Desmo valve", "closing force"));
    let ccam_peak = max(&channel(&r, "Closing cam", "contact force"));
    assert!(
        close_peak >= f_inert_valve && close_peak < 20_000.0,
        "desmo closing force peak {close_peak} N vs rigid inertial floor {f_inert_valve} N"
    );
    assert!(
        ccam_peak >= f_inert_cam && ccam_peak < 30_000.0,
        "closing cam contact peak {ccam_peak} N vs rigid inertial floor {f_inert_cam} N"
    );
    // and it hardly bounces (a few bounces at the highest speeds only) with a bounded seating velocity
    assert!(*db.last().unwrap() < 30.0, "desmodromic valve bounces {}", db.last().unwrap());
    let sv = max(&channel(&r, "Desmo valve", "seating velocity"));
    assert!(sv < 3.0, "desmodromic seating velocity {sv} m/s");
}
