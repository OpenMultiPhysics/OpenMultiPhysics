//! Behavioral validation of `sens_radar` range and Doppler radial velocity against kinematics.
//!
//! Geometry: a stationary radar sits at the origin looking along `+x`. A large flat target box
//! (front face at `x(0) = R0 = 10.0 m`) moves along `+x` at constant velocity `v_r = +4.0 m/s`
//! (receding from the sensor, zero gravity).
//!
//! Analytic reference:
//! - Front-face range: `R(t) = R0 + v_r * t = 10.0 + 4.0 * t [m]`.
//! - Doppler radial velocity magnitude: `|v_r| = 4.0 m/s`.
//!
//! Tolerance: `< 2%` relative on both range and Doppler speed (covers finite beam angular spread
//! across the flat target face and ray-tracing step synchronization).
//! Skips visibly when Chrono::Sensor lacks a ray-tracing backend (`sensor_available() < 2`).

use crate::common::*;

#[test]
fn radar_tracks_moving_target_range_and_doppler_velocity() {
    if omp::chrono::sensor_available() < 2 {
        skip_note("Chrono::Sensor ray-tracing backend not available for sens_radar");
        return;
    }

    const R0: f64 = 10.0;
    const VR: f64 = 4.0;
    const HALF_THICK: f64 = 0.5;

    let mut bld = B::new("radar_range_doppler", "");
    let host = bld.add(
        "body",
        "Platform",
        0.0,
        0.0,
        &[("mass_mode", ch("Point mass")), ("fixed", b(true)), ("pos", v3(0.0, 0.0, 1.0))],
    );
    let radar = bld.add(
        "sens_radar",
        "Radar",
        180.0,
        0.0,
        &[
            ("rate", n(100.0)),
            ("h_samples", i(16)),
            ("v_samples", i(8)),
            ("hfov", n(12.0)),
            ("vfov", n(8.0)),
            ("max_dist", n(50.0)),
            ("store_raw", b(true)),
        ],
    );
    bld.con(radar, "body", host, "frame");

    // Large target box centered at x = R0 + HALF_THICK so its front face starts at x = R0.
    let target = bld.add(
        "body",
        "Target",
        0.0,
        160.0,
        &[
            ("mass_mode", ch("Given mass (scaled inertia)")),
            ("mass", n(50.0)),
            ("pos", v3(R0 + HALF_THICK, 0.0, 1.0)),
            ("vel", v3(VR, 0.0, 0.0)),
        ],
    );
    bld.set_geom(target, box_asset("TargetBox", [0.0; 3], [2.0 * HALF_THICK, 4.0, 4.0], [0.0; 3]));

    bld.p.study.kind = StudyKind::Transient;
    bld.p.study.gravity = [0.0; 3];
    bld.p.study.t_end = 1.0;
    bld.p.study.dt = 0.01;
    bld.p.study.out_dt = 0.05;

    let r = run(&bld.p, 0);
    let det = channel(&r, "Radar", "detections");
    let near = channel(&r, "Radar", "nearest range");
    let speed = channel(&r, "Radar", "mean relative speed");

    let mut checked = 0usize;
    let mut max_r_err = 0.0_f64;
    let mut max_v_err = 0.0_f64;
    for (k, &t) in r.time.iter().enumerate() {
        if det[k] < 1.0 || t < 0.1 {
            continue;
        }
        let r_ref = R0 + VR * t;
        max_r_err = max_r_err.max(rel(near[k], r_ref));
        max_v_err = max_v_err.max(rel(speed[k].abs(), VR));
        checked += 1;
    }
    measure("radar_max_range_rel_err", max_r_err, 0.0);
    measure("radar_max_doppler_rel_err", max_v_err, 0.0);
    assert!(checked >= 5, "expected >= 5 radar scan samples with detections, got {checked}");
    assert!(max_r_err < 0.02, "radar nearest range relative error {max_r_err:.4} >= 0.02");
    assert!(max_v_err < 0.02, "radar Doppler speed relative error {max_v_err:.4} >= 0.02");
}
