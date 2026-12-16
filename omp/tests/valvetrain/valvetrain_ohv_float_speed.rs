//! Pushrod valvetrain on a speed ramp: below the float speed the valve follows the kinematic lift of the cam (rocker ratio
//! times cam lift less the lash) and seats on the spring preload without bouncing; around the kinematic float speed
//! ω² = F_spring(x) / (m_eff·|x″|) the valve starts to bounce and then flies off the cam.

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

/// Independent polydyne cam flank lift and second derivative (h, d^2h/dphi^2) [m, m/rad^2]
/// for kinematic float speed calculation: omega^2 = min_{x>0, x''<0} F_spring(x) / (m_eff * |x''|).
fn polydyne_kinematic_float_rpm(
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
) -> f64 {
    // Polydyne f(x) = 1 + c2 x^2 + c4 x^4 + c6 x^6 + c8 x^8 with f(1)=f'(1)=f''(1)=0, c2 = -kn/2
    let c2 = -0.5 * kn;
    // Closed-form inverse of [[1,1,1],[4,6,8],[12,30,56]] applied to [-(1+c2), -2 c2, -2 c2]:
    let b0 = -(1.0 + c2);
    let b1 = -2.0 * c2;
    let b2 = -2.0 * c2;
    let c4 = (48.0 * b0 - 13.0 * b1 + b2) / 8.0;
    let c6 = (-32.0 * b0 + 11.0 * b1 - b2) / 4.0;
    let c8 = (24.0 * b0 - 9.0 * b1 + b2) / 8.0;
    let df = dur_deg.to_radians();
    let thr = ramp_dur_deg.to_radians();
    let dm = df - thr;
    let mut best_w2 = f64::INFINITY;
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
        if x > 0.0 && xpp < -1e-9 {
            let fs = preload + rate * x;
            best_w2 = best_w2.min(fs / (m_eff * (-xpp)));
        }
    }
    best_w2.sqrt() * 30.0 / std::f64::consts::PI
}

#[test]
fn ohv_valve_follows_the_cam_up_to_the_float_speed() {
    let p = demo_id("vt_ohv_pushrod");
    let r = run(&p, 0);
    let t = &r.time;
    let at = |s: f64| t.iter().position(|x| *x >= s - 1e-9).unwrap();
    let lift = channel(&r, "Valve", "lift");
    let kin = channel(&r, "Valve", "kinematic lift");
    let bounces = channel(&r, "Valve", "bounces");
    let seat = channel(&r, "Valve", "seat force");
    // the kinematic lift: 1.6 × 6.5 mm cam lift less 0.25 mm lash
    let kmax = kin.iter().cloned().fold(f64::MIN, f64::max);
    assert!((kmax - 10.15).abs() < 0.02, "kinematic peak lift {kmax} mm");
    // cam speed below 1750 rpm (t < 0.75 s): the real lift follows the kinematic lift within the train compliance
    let i1 = at(0.7);
    let peak = lift[..i1].iter().cloned().fold(f64::MIN, f64::max);
    assert!(peak > kmax - 0.25 && peak < kmax + 0.1, "peak lift {peak} mm below the float speed, kinematic {kmax} mm");
    assert_eq!(bounces[i1] as i64, 0, "no bounce below the float speed");
    // seated at the base circle the spring preload (340 N) holds the valve on its seat
    let i0 = at(0.25);
    let fs = (0..i0).rev().find(|&i| lift[i].abs() < 0.01).map(|i| seat[i]).unwrap();
    assert!((fs - 340.0).abs() < 2.0, "seat force {fs} N, spring preload 340 N");
    // kinematic float speed from reduced mass (valve 113 g + spring 30/3 g + (lifter 75 g + pushrod 50 g)/r^2 + rocker 77 kg·mm²/40² mm²)
    let r_arm = 40.0 / 25.0;
    let m_eff = 0.113 + 0.030 / 3.0 + (0.075 + 0.050) / (r_arm * r_arm) + 77.0 / (40.0 * 40.0);
    let nf_exact = polydyne_kinematic_float_rpm(6.5e-3, 62.0, 0.20e-3, 18.0, 4.0, r_arm, 0.25e-3, 340.0, 52.0e3, m_eff);
    let nf = metric(&r, "Valve", "kinematic float speed (cam)");
    assert!(rel(nf, nf_exact) < 0.03, "kinematic float speed {nf} rpm vs analytic {nf_exact} rpm");
    // above it the valve bounces and flies off the cam
    let nb = *bounces.last().unwrap();
    assert!(nb > 10.0, "bounces {nb}");
    let vmax = metric(&r, "Valve", "maximum lift");
    assert!(vmax > 13.0, "maximum lift {vmax} mm above the float speed");
    let sep = metric(&r, "Valve", "cam separation events (float)");
    assert!(sep > 0.0, "cam separation events {sep}");
    // the seating velocity grows with the speed: ~0.1 m/s at 1250 rpm, m/s above the float speed
    let sv = channel(&r, "Valve", "seating velocity");
    assert!(sv[at(0.25)] < 0.3, "seating velocity {} m/s at 1250 rpm", sv[at(0.25)]);
    let svmax = sv.iter().cloned().fold(f64::MIN, f64::max);
    assert!(svmax > 2.0, "peak seating velocity {svmax} m/s");
}
