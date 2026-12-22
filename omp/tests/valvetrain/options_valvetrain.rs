//! Valvetrain choice options: the cam lift laws (cycloidal, harmonic) and the follower faces (flat, crowned) of the
//! bucket tappet, the finger follower and the desmodromic closing arm.
//!
//! Cam laws (Rothbart, Cam Design Handbook; Norton, Cam Design and Manufacturing Handbook) with the lift H = 9 mm and the
//! flank angle D = 65 deg = 1.1345 rad: cycloidal h = H (s - sin(2 pi s) / (2 pi)), s = phi / D, peak velocity 2 H / D, peak
//! acceleration 2 pi H / D^2; harmonic h = H / 2 (1 - cos(pi s)), peak velocity pi H / (2 D), peak acceleration
//! pi^2 H / (2 D^2). A flat follower sees the radius of curvature rho = r_b + h + h'' of the profile.
//!
//! Follower faces (Johnson, Contact Mechanics, Eq. 4.43 and 4.45): a line contact of the cam (radius rho) on a face with
//! the crown R_c has the relative radius 1/R = 1/rho + 1/R_c and the peak pressure p0 = sqrt(F E* / (pi b R)), so at the
//! same load the stress of the crowned face exceeds that of the flat face by sqrt(1 + rho / R_c). The face does not
//! enter the dynamics: the cam torque and the lift are identical for every face.

use crate::common::*;
use std::f64::consts::PI;

/// Sets attribute `key` of every component of kind `kind`.
fn set_all(p: &mut Project, kind: &str, key: &str, v: Value) {
    for c in p.components.iter_mut().filter(|c| c.kind == kind) {
        c.params.insert(key.into(), v.clone());
    }
}

const D_DEG: f64 = 65.0;

/// Radius of curvature [mm] of a flat follower on the 3-4-5 lobe of the lift `lift` [mm] and the base circle `r_b` [mm]
/// at the cam angle `phi` [deg] (nose at 180 deg, flanks of 65 deg, no ramps).
fn rho_poly345(lift: f64, r_b: f64, phi: f64) -> f64 {
    let d = D_DEG.to_radians();
    let u = D_DEG - (phi - 180.0).abs();
    if u <= 0.0 {
        return r_b;
    }
    let s = u / D_DEG;
    let h = lift * (10.0 * s.powi(3) - 15.0 * s.powi(4) + 6.0 * s.powi(5));
    let a = lift * (60.0 * s - 180.0 * s.powi(2) + 120.0 * s.powi(3)) / (d * d);
    r_b + h + a
}

/// Smallest radius of curvature [mm] of a lobe with the lift `lift` [mm] over the base circle `r_b` [mm], given the
/// lift law `h(s)` and its second derivative with respect to s (both per unit lift).
fn rho_min(lift: f64, r_b: f64, h: impl Fn(f64) -> f64, h2: impl Fn(f64) -> f64) -> f64 {
    let d = D_DEG.to_radians();
    (0..=200_000)
        .map(|k| {
            let s = k as f64 / 200_000.0;
            r_b + lift * h(s) + lift * h2(s) / (d * d)
        })
        .fold(f64::INFINITY, f64::min)
}

#[test]
fn cam_lift_laws_cycloidal_and_harmonic_reproduce_the_textbook_peaks() {
    let (h, base_r) = (9.0_f64, 40.0_f64);
    let d = D_DEG.to_radians();
    let w = 600.0 * 2.0 * PI / 60.0;
    // (kind, key, option): the closed forms below belong to the row at the same index
    let rows = [
        ("vt_cam", "profile", "Polynomial 3-4-5"),
        ("vt_cam", "profile", "Cycloidal"),
        ("vt_cam", "profile", "Harmonic"),
    ];
    // peak acceleration [mm/rad^2] and peak lift velocity [mm/rad] of each law
    let accel = [10.0 * 3.0_f64.sqrt() / 3.0 * h / (d * d), 2.0 * PI * h / (d * d), PI * PI * h / (2.0 * d * d)];
    let vel = [1.875 * h / d, 2.0 * h / d, PI * h / (2.0 * d)];
    let rmin = [
        rho_min(h, base_r, |s| 10.0 * s.powi(3) - 15.0 * s.powi(4) + 6.0 * s.powi(5), |s| {
            60.0 * s - 180.0 * s.powi(2) + 120.0 * s.powi(3)
        }),
        rho_min(h, base_r, |s| s - (2.0 * PI * s).sin() / (2.0 * PI), |s| 2.0 * PI * (2.0 * PI * s).sin()),
        rho_min(h, base_r, |s| 0.5 * (1.0 - (PI * s).cos()), |s| 0.5 * PI * PI * (PI * s).cos()),
    ];
    let mut peaks = vec![];
    for (i, (kind, key, option)) in rows.iter().enumerate() {
        let mut p = demo_id("vt_cam_profile_laws_flat_follower_cases");
        set_attr(&mut p, kind, key, ch(option));
        let r = run(&p, 0);
        let a_max = metric(&r, "Cam", "profile maximum acceleration");
        let a_min = metric(&r, "Cam", "profile maximum deceleration");
        let lift = metric(&r, "Cam", "profile maximum lift");
        let rho = metric(&r, "Cam", "smallest radius of curvature");
        let v_peak = channel(&r, "Cam", "lift velocity").iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let tag = option.replace([' ', '-'], "_");
        measure(&format!("vt_cam_{tag}_a_max"), a_max, accel[i]);
        measure(&format!("vt_cam_{tag}_a_min"), a_min, -accel[i]);
        measure(&format!("vt_cam_{tag}_rho_min"), rho, rmin[i]);
        measure(&format!("vt_cam_{tag}_v_peak"), v_peak, w * vel[i] * 1e-3);
        // the generated lobe reaches the requested lift and the tabulated peaks follow the closed forms: peak
        // accelerations to 1.5e-6 (7.3e-7 observed at most), the smallest radius of curvature to 6e-6 (3.1e-6) and the
        // sampled velocity peak to 4e-5 (2.2e-5)
        let tol_a = 1.5e-6;
        assert!((lift - h).abs() < 1e-3 * h, "{option}: peak lift {lift} mm");
        assert!((a_max - accel[i]).abs() < tol_a * accel[i], "{option}: peak acceleration {a_max} against {}", accel[i]);
        assert!((a_min + accel[i]).abs() < tol_a * accel[i], "{option}: peak deceleration {a_min} against {}", -accel[i]);
        assert!((rho - rmin[i]).abs() < 6e-6 * rmin[i], "{option}: smallest radius of curvature {rho} against {}", rmin[i]);
        // 600 rpm is sampled every 0.18 deg: the velocity peak sits on a flat maximum of the law
        assert!(
            (v_peak - w * vel[i] * 1e-3).abs() < 4e-5 * w * vel[i] * 1e-3,
            "{option}: peak lift velocity {v_peak} m/s against {}",
            w * vel[i] * 1e-3
        );
        peaks.push((a_max, v_peak));
    }
    // the laws differ in the documented direction: the cycloidal flank is the fastest and has the highest acceleration
    // peak, the harmonic flank the slowest and the lowest (12.45 < 14.88 < 15.87 mm/rad, 34.5 < 40.4 < 43.9 mm/rad^2)
    assert!(peaks[2].0 < peaks[0].0 && peaks[0].0 < peaks[1].0, "acceleration peaks {peaks:?}");
    assert!(peaks[2].1 < peaks[0].1 && peaks[0].1 < peaks[1].1, "velocity peaks {peaks:?}");
}

/// One face row: (kind, key, option, cam of the pair, lift of the cam [mm], crowned).
type FaceRow = (&'static str, &'static str, &'static str, &'static str, f64, bool);

#[test]
fn follower_faces_set_the_hertz_stress_and_leave_the_dynamics_alone() {
    let (r_crown, base_r) = (100.0_f64, 45.0_f64);
    let rows: [FaceRow; 6] = [
        ("vt_tappet", "face", "Flat tappet face", "Bucket cam", 9.0, false),
        ("vt_tappet", "face", "Crowned (mushroom) tappet face", "Bucket cam", 9.0, true),
        ("vt_rocker", "face", "Flat tappet face", "Finger cam", 6.0, false),
        ("vt_rocker", "face", "Crowned (mushroom) tappet face", "Finger cam", 6.0, true),
        ("vt_desmo", "face", "Flat tappet face", "Closing cam", 9.0, false),
        ("vt_desmo", "face", "Crowned (mushroom) tappet face", "Closing cam", 9.0, true),
    ];
    let mut runs = vec![];
    for (kind, key, option, _, _, _) in rows {
        let mut p = demo_id("vt_follower_faces_hertz_cases");
        // every pair on the flat face, the face under test as listed
        for k in ["vt_tappet", "vt_rocker", "vt_desmo"] {
            set_all(&mut p, k, "face", ch("Flat tappet face"));
            set_all(&mut p, k, "r_crown", n(r_crown));
        }
        set_all(&mut p, kind, key, ch(option));
        runs.push(run(&p, 0));
    }
    for pair in 0..3 {
        let (flat, crown) = (&runs[2 * pair], &runs[2 * pair + 1]);
        let (kind, _, _, cam, lift, _) = rows[2 * pair];
        let s_flat = channel(flat, cam, "Hertz stress");
        let s_crown = channel(crown, cam, "Hertz stress");
        let angle = channel(flat, cam, "angle");
        // the face does not enter the dynamics: same cam torque, same cam force, same lift
        for name in ["peak torque on the camshaft", "mean load torque on the camshaft"] {
            let (a, b) = (metric(flat, cam, name), metric(crown, cam, name));
            assert!((a - b).abs() <= 1e-6 * a.abs().max(1e-12), "{kind}: {name} {a} (flat) against {b} (crowned)");
        }
        // both faces see the same smallest radius of curvature of the cam, the closed form of a 3-4-5 lobe
        let (rho_f, rho_c) =
            (metric(flat, cam, "smallest radius of curvature"), metric(crown, cam, "smallest radius of curvature"));
        let rho_exact = (0..=130_000)
            .map(|k| rho_poly345(lift, base_r, 115.0 + k as f64 * 1e-3))
            .fold(f64::INFINITY, f64::min);
        assert!((rho_f - rho_c).abs() < 1e-9, "{kind}: {rho_f} and {rho_c} mm");
        assert!((rho_f - rho_exact).abs() < 1e-3 * rho_exact, "{kind}: smallest radius {rho_f} against {rho_exact} mm");
        // peak stress sample of the flat run
        let (i_pk, s_pk) = s_flat.iter().enumerate().fold((0, 0.0), |m, (i, v)| if *v > m.1 { (i, *v) } else { m });
        assert!(s_pk > 0.2, "{kind}: the flat face carries a stress of {s_pk} MPa at the peak");
        // closed-form bracket of the ratio of the stresses at that sample: the cam angle of the output sample is
        // uncertain by the step of the solver (0.72 deg at 600 rpm and 0.2 ms) and the output spacing
        let phi = angle[i_pk].rem_euclid(360.0);
        let (mut lo, mut hi) = (f64::INFINITY, 0.0_f64);
        for k in -30..=30 {
            let rho = rho_poly345(lift, base_r, phi + k as f64 * 0.05);
            lo = lo.min(rho);
            hi = hi.max(rho);
        }
        let ratio = s_crown[i_pk] / s_pk;
        let (r_lo, r_hi) = ((1.0 + lo / r_crown).sqrt(), (1.0 + hi / r_crown).sqrt());
        measure(&format!("{kind}_crown_to_flat_stress_ratio"), ratio, (r_lo * r_hi).sqrt());
        assert!(
            ratio > r_lo * 0.998 && ratio < r_hi * 1.002,
            "{kind}: stress ratio crowned / flat {ratio} outside [{r_lo}, {r_hi}] at {phi} deg"
        );
        // the crowned face never relieves the contact: its stress is above the flat face wherever the contact carries load
        for (k, (sf, sc)) in s_flat.iter().zip(&s_crown).enumerate() {
            if *sf > 0.05 * s_pk {
                assert!(*sc >= 0.999 * sf, "{kind}: sample {k}: crowned {sc} MPa below flat {sf} MPa");
            }
        }
        let (pk_f, pk_c) = (metric(flat, cam, "peak Hertz stress"), metric(crown, cam, "peak Hertz stress"));
        assert!(pk_c > 1.02 * pk_f, "{kind}: peak stress {pk_c} MPa (crowned) against {pk_f} MPa (flat)");
    }
}
