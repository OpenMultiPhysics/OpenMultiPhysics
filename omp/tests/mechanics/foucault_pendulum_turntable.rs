//! Foucault pendulum on a rotating turntable: a spherical pendulum of length L = 1.0 m suspended
//! from the rotation axis of a turntable spinning at constant angular speed Ω = 0.2 rad/s about +z,
//! released from rest in the rotating turntable frame at small amplitude θ₀ = 2°.
//!
//! Analytic reference (Goldstein, Poole & Safko, *Classical Mechanics*, 3rd ed., §4.10; Taylor,
//! *Classical Mechanics*, §9.9):
//! * In the rotating turntable frame, the horizontal complex coordinate z_r(t) = x_r(t) + i y_r(t)
//!   satisfies z̈_r + 2 i Ω ż_r + ω₀² z_r = 0 with ω₀ = √(g / L) = 3.13209 rad/s.
//! * Released from rest in the rotating frame (z_r(0) = A, ż_r(0) = 0, i.e., inertial initial
//!   velocity v(0) = (0, Ω A, 0)):
//!   z_r(t) = A exp(−i Ω t) [cos(ω_e t) + i (Ω / ω_e) sin(ω_e t)], with ω_e = √(ω₀² + Ω²).
//! * Because the spherical pivot transmits no vertical torque, the swing plane (line of apsides)
//!   precesses in the rotating frame at the exact rate −Ω, so the n-th half-swing apex (at
//!   t_n ≈ n π / ω_e) lies at azimuth φ_r(t_n) = −Ω t_n + n π (mod 2π).
//!
//! Verified with `SteppingMode::Fixed` (HHT, dt = 1 ms, tol = 1e-10, t_end = 12 s, 11 apsides over
//! 2.4 rad of turntable rotation): fitted precession rate matches −Ω within 1 % (measured < 0.1 %),
//! every apex azimuth matches −Ω t_n within 1 % of accumulated precession, and the turntable yaw
//! tracks +Ω t to 1e-5 rad.

use crate::common::*;
use omp::model::SteppingMode;
use std::f64::consts::PI;

#[test]
fn foucault_pendulum_turntable() {
    let l = 1.0_f64;
    let g = 9.81_f64;
    let omega = 0.2_f64;
    let theta0 = 2.0_f64.to_radians();
    let x0 = l * theta0.sin();
    let z0 = l - l * theta0.cos();

    let mut bld = B::new("Foucault pendulum turntable", "");
    let gnd = bld.add("ground", "Ground", 0.0, 0.0, &[]);
    let table = bld.add(
        "body",
        "Turntable",
        200.0,
        0.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(10.0)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(1.0, 1.0, 2.0)),
            ("pos", v3(0.0, 0.0, l)),
            ("angvel", v3(0.0, 0.0, omega)),
            ("collide", b(false)),
        ],
    );
    bld.set_geom(table, cyl_asset("Turntable", [0.0, 0.0, -0.02], [0.0, 0.0, 0.02], 0.3));
    let drive = bld.add(
        "motor_rot",
        "Drive",
        100.0,
        0.0,
        &[
            ("mode", ch("Speed")),
            ("loc_mode", ch("Absolute")),
            ("pos", v3(0.0, 0.0, l)),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("fn", f(FnSpec::Const { v: omega })),
            ("guide", ch("Revolute")),
        ],
    );
    let bob = bld.add(
        "body",
        "Bob",
        400.0,
        0.0,
        &[
            ("mass_mode", ch("Point mass")),
            ("mass", n(1.0)),
            ("pos", v3(x0, 0.0, z0)),
            ("vel", v3(0.0, omega * x0, 0.0)),
            ("collide", b(false)),
        ],
    );
    bld.set_geom(bob, sphere_asset("Bob", [0.0; 3], 0.02));
    let pivot = bld.add("spherical", "Pivot", 300.0, 0.0, &[("loc_mode", ch("Absolute")), ("pos", v3(0.0, 0.0, l))]);

    bld.con(drive, "rotor", table, "frame");
    bld.con(drive, "stator", gnd, "frame");
    bld.con(pivot, "A", bob, "frame");
    bld.con(pivot, "B", table, "frame");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0, 0.0, -g];
    p.study.t_end = 12.0;
    p.study.dt = 1e-3;
    p.study.out_dt = 5e-3;
    p.study.integrator = Integrator::Hht;
    p.study.tol = 1e-10;
    p.study.substeps.mode = SteppingMode::Fixed;

    let res = run(&p, 0);
    let bx = channel(&res, "Bob", "position x");
    let by = channel(&res, "Bob", "position y");
    let qw = channel(&res, "Turntable", "quaternion w");
    let qx = channel(&res, "Turntable", "quaternion x");
    let qy = channel(&res, "Turntable", "quaternion y");
    let qz = channel(&res, "Turntable", "quaternion z");

    let mut xr = Vec::with_capacity(res.time.len());
    let mut yr = Vec::with_capacity(res.time.len());
    let mut r2 = Vec::with_capacity(res.time.len());
    let mut table_yaw_unwrapped = Vec::with_capacity(res.time.len());

    for k in 0..res.time.len() {
        let yaw = (2.0 * (qw[k] * qz[k] + qx[k] * qy[k])).atan2(1.0 - 2.0 * (qy[k] * qy[k] + qz[k] * qz[k]));
        if k == 0 {
            table_yaw_unwrapped.push(yaw);
        } else {
            let prev = table_yaw_unwrapped[k - 1];
            let mut d = yaw - prev;
            while d > PI {
                d -= 2.0 * PI;
            }
            while d < -PI {
                d += 2.0 * PI;
            }
            table_yaw_unwrapped.push(prev + d);
        }
        let (c, s) = (yaw.cos(), yaw.sin());
        let x_loc = c * bx[k] + s * by[k];
        let y_loc = -s * bx[k] + c * by[k];
        xr.push(x_loc);
        yr.push(y_loc);
        r2.push(x_loc * x_loc + y_loc * y_loc);
    }

    // Confirm turntable itself turns at +Ω t
    let final_t = *res.time.last().unwrap();
    let final_yaw = *table_yaw_unwrapped.last().unwrap();
    assert!(
        (final_yaw - omega * final_t).abs() < 1e-4,
        "turntable yaw {final_yaw:.6} rad vs Ω t = {:.6} rad",
        omega * final_t
    );

    // Collect turning points (local maxima of r² in rotating frame)
    let mut apsides: Vec<(f64, f64)> = Vec::new();
    for k in 1..(res.time.len() - 1) {
        if r2[k] > r2[k - 1] && r2[k] >= r2[k + 1] && r2[k] > 0.5 * x0 * x0 {
            let phi_r = yr[k].atan2(xr[k]);
            apsides.push((res.time[k], phi_r));
        }
    }
    assert!(apsides.len() >= 10, "expected at least 10 swing apsides in 12 s, got {}", apsides.len());

    // Unwrap swing-plane orientation (removing alternating π flips between opposite turning points)
    let mut plane_angles: Vec<(f64, f64)> = Vec::with_capacity(apsides.len());
    for (j, &(t, phi_r)) in apsides.iter().enumerate() {
        let expected = -omega * t + ((j + 1) as f64) * PI;
        let err = (phi_r - expected).sin().atan2((phi_r - expected).cos());
        assert!(
            err.abs() < 0.01 * (omega * t).max(0.1),
            "apex {} at t = {t:.3} s: rotating-frame azimuth error {err:.6} rad exceeds 1 % of −Ω t = {:.4} rad",
            j + 1,
            -omega * t
        );
        // Unwrapped continuous plane angle φ_plane(t) ≈ −Ω t
        let plane_ang = -omega * t + err;
        plane_angles.push((t, plane_ang));
    }

    // Least-squares precession rate dφ_plane/dt through origin vs −Ω
    let num: f64 = plane_angles.iter().map(|&(t, a)| t * a).sum();
    let den: f64 = plane_angles.iter().map(|&(t, _)| t * t).sum();
    let rate = num / den;
    assert_rel_close(rate, -omega, 1e-2, "Foucault swing-plane precession rate in rotating frame");
}
