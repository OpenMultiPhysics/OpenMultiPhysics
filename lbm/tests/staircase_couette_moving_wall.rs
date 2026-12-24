//! Circular Couette flow with halfway (staircase) bounce-back walls while the inner wall turns and is re-voxelized:
//! the moving-wall term on covered and uncovered cells.
//!
//! Reference: the steady torque per unit depth |T| = 4 pi mu Omega R1^2 R2^2 / (R2^2 - R1^2) on each wall
//! (Landau and Lifshitz, Fluid Mechanics, 2nd ed., 1987, section 18). Halfway bounce-back places a polygonal
//! cylinder on a staircase, a first-order wall position error; the error of the turning case must not exceed the
//! error of the same geometry re-voxelized rarely, which carries the staircase error alone. A polygon turning in
//! place covers and uncovers the cells within its facet sagitta at every re-voxelization. When the populations of
//! those cells count the Ladd moving-wall term twice, every flip leaves a spurious angular impulse, and the torque
//! error grows with the re-voxelization rate.
//!
//! Setup as in `ibb_couette_torque`: R2 = 2 R1, D2Q9, BGK, FP32, tau = 0.8, wall speed 0.02, polygons with
//! max(256, 8 R2) corners off the lattice nodes, periodic box, 6 viscous times in 10 `STEP` blocks, staircase walls.
//!
//! Measured (torque error in %, inner / outer):
//! * re-voxelized once per block (reference): R1 = 8: +3.784 / +3.786, 16: +1.768 / +1.770, 32: +1.029 / +1.036;
//! * re-voxelized every 10 steps: +3.783 / +3.786, +1.801 / +1.810, +1.011 / +1.017 (observed order of the mean
//!   error from 8 to 32: 0.95); before the moving-wall term was corrected for staircase walls: R1 = 16
//!   +1.826 / +1.893, R1 = 32 +1.077 / +1.074;
//! * re-voxelized every step, R1 = 16: +1.809 / +1.812 (before the correction +1.985 / +1.996).
//! The torques of the two walls balance to 0.010 % or better (0.066 % before the correction at R1 = 16).
//!
//! Tolerances: the turning case within 0.06 % (every 10 steps) and 0.10 % (every step) of the reference error of the
//! same radius (measured at most 0.040 and 0.042; before the correction 0.123 and 0.226), order 0.7 to 1.2, torque
//! balance within 0.03 %.
//!
//! Skipped visibly (`OMP-SKIP` line) when no compute device is present; `OMP_REQUIRE_LBM=1` turns the skip into a
//! failure. Run: about 55 s in release mode.

mod common;

use common::*;
use std::f64::consts::PI;

const TAU: f64 = 0.8;
const UT: f64 = 0.02;

/// Relative torque errors `(inner, outer, (T_inner + T_outer) / T)` of a Couette run; `revox = None` re-voxelizes
/// once per block.
fn couette(r1: usize, ibb: bool, revox: Option<u64>) -> (f64, f64, f64) {
    let r1f = r1 as f64;
    let r2 = 2.0 * r1f;
    let l = r2 + 6.0;
    let n = (2.0 * l).ceil() as usize + 2;
    let nu = (TAU - 0.5) / 3.0;
    let cx = n as f64 / 2.0 + 0.13;
    let cy = n as f64 / 2.0 + 0.29;
    let nv = 256_usize.max((8.0 * r2) as usize);
    let om = UT / r1f;

    let mut cli = Lbm::spawn();
    cli.send(&format!("INIT {n} {n} 1 {nu:.6e} 0 0 0 0 0 -1 lattice=D2Q9 fp=FP32 thermal=0 ibb={}", u8::from(ibb)));
    for f in ["x0", "x1", "y0", "y1"] {
        cli.send(&format!("BOUNDARY {f} periodic 0 0 0 1 1"));
    }
    cli.send_header_payload("OBJECT 0 poly 0", &format!("POLY {nv}"), &circle_poly(r1f, nv));
    let mut outer: Vec<f64> = vec![l, 0.0, l, l, -l, l, -l, -l, l, -l, l, 0.0, r2, 0.0];
    for k in 1..nv {
        let a = -2.0 * PI * k as f64 / nv as f64;
        outer.extend_from_slice(&[r2 * a.cos(), r2 * a.sin()]);
    }
    outer.extend_from_slice(&[r2, 0.0]);
    let outer: Vec<f32> = outer.iter().map(|&v| v as f32).collect();
    cli.send_header_payload("OBJECT 1 poly 0", &format!("POLY {}", outer.len() / 2), &outer);
    cli.send(&format!("POSE 0 {cx} {cy} 0.5 1 0 0 0 0 0 0 0 0 {om:.6e}"));
    cli.send(&format!("POSE 1 {cx} {cy} 0.5 1 0 0 0 0 0 0 0 0 {:.6e}", 0.0));
    cli.send("START");

    let steps = (6.0 * (r2 - r1f).powi(2) / nu) as u64;
    let chunk = 500_u64.max(steps / 10);
    let rv = revox.unwrap_or(chunk).min(chunk);
    let mut reply = Vec::new();
    for _ in 0..10 {
        reply = cli.send(&format!("STEP {chunk} {rv} 0"));
    }
    cli.quit();

    let t_an = 4.0 * PI * nu * om * r1f * r1f * r2 * r2 / (r2 * r2 - r1f * r1f);
    let (ti, to) = (force(&reply, 0)[5], force(&reply, 1)[5]);
    (ti.abs() / t_an - 1.0, to.abs() / t_an - 1.0, (ti + to) / t_an)
}

#[test]
fn staircase_couette_torque_with_turning_wall_matches_rarely_revoxelized_reference() {
    if !require_device("staircase_couette_torque_with_turning_wall_matches_rarely_revoxelized_reference") {
        return;
    }
    let radii = [8_usize, 16, 32];
    let mut mean_fine = Vec::new();
    for &r1 in &radii {
        let (ri, ro, _) = couette(r1, false, None);
        let (ei, eo, bal) = couette(r1, false, Some(10));
        assert!(
            (ei - ri).abs() < 6e-4 && (eo - ro).abs() < 6e-4,
            "R1 = {r1}, re-voxelized every 10 steps: torque errors {:+.3} / {:+.3} % against {:+.3} / {:+.3} % when re-voxelized once per block",
            100.0 * ei,
            100.0 * eo,
            100.0 * ri,
            100.0 * ro
        );
        assert!(bal.abs() < 3e-4, "R1 = {r1}, re-voxelized every 10 steps: torque balance {:+.3} %", 100.0 * bal);
        mean_fine.push(0.5 * (ei.abs() + eo.abs()));
    }
    let order = (mean_fine[0] / mean_fine[2]).ln() / 4.0_f64.ln();
    assert!((0.7..=1.2).contains(&order), "staircase walls, turning: order {order:.2} from R1 = 8 to 32 ({mean_fine:?})");

    let (ri, ro, _) = couette(16, false, None);
    let (ei, eo, bal) = couette(16, false, Some(1));
    assert!(
        (ei - ri).abs() < 1e-3 && (eo - ro).abs() < 1e-3,
        "R1 = 16, re-voxelized every step: torque errors {:+.3} / {:+.3} % against {:+.3} / {:+.3} %",
        100.0 * ei,
        100.0 * eo,
        100.0 * ri,
        100.0 * ro
    );
    assert!(bal.abs() < 3e-4, "R1 = 16, re-voxelized every step: torque balance {:+.3} %", 100.0 * bal);
}
