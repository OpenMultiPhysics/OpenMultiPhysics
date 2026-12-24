//! Circular Couette flow between a rotating inner cylinder and a fixed outer cylinder: wall torque with halfway
//! (staircase) and interpolated (Bouzidi) bounce-back, with coarse and fine re-voxelization of the moving wall.
//!
//! Reference: the steady flow between cylinders of radii R1 < R2, the inner one turning at Omega, has the torque per
//! unit depth |T| = 4 pi mu Omega R1^2 R2^2 / (R2^2 - R1^2) on each wall, opposite in sign (Landau and Lifshitz,
//! Fluid Mechanics, 2nd ed., 1987, section 18). Interpolated bounce-back for moving curved walls (Bouzidi, Firdaouss
//! and Lallemand, Phys. Fluids 13, 2001) is second order in the wall position; the staircase wall of halfway
//! bounce-back is first order.
//!
//! A rotating body is re-voxelized while it turns: fluid cells are covered and uncovered, which matters even for a
//! polygonal cylinder rotating in place (the cells within the facet sagitta flip). The covered cell's outgoing
//! populations and the new fluid cell's populations must carry the moving-wall term exactly once, or every flip leaves
//! a spurious angular impulse that grows with the re-voxelization rate. The fine case below checks that the torque
//! keeps converging when the wall is re-voxelized every 10 steps.
//!
//! Setup: R2 = 2 R1, D2Q9, BGK, FP32, tau = 0.8, wall speed 0.02 (Omega = 0.02 / R1). Both walls are polygons with
//! max(256, 8 R2) corners: the inner disk (object 0) and a square block with a circular hole (object 1), centered
//! off the lattice nodes (+0.13, +0.29), in a periodic box of side 2 (R2 + 6) + 2. The run lasts 6 viscous times
//! (R2 - R1)^2 / nu, in 10 equal `STEP` blocks; the torques of the last block are its mean over the block.
//!
//! Measured (torque error in % of the analytic value, inner / outer wall):
//! * re-voxelized once per block, interpolated: R1 = 8: +0.218 / +0.244, 16: +0.072 / +0.086, 32: +0.009 / +0.027
//!   (observed order of the mean error from 8 to 32: 1.84);
//! * same, staircase: +3.784 / +3.786, +1.768 / +1.770, +1.029 / +1.036 (order 0.94);
//! * re-voxelized every 10 steps, interpolated: R1 = 16: +0.127 / +0.122, 32: +0.001 / +0.027. Before the
//!   moving-wall term was corrected on covered and uncovered cells, the same runs gave +0.141 / +0.202 and
//!   +0.078 / +0.126.
//! The torques of the two walls balance to 0.026 % or better in every run.
//!
//! Tolerances: interpolated errors below 0.30 / 0.12 / 0.04 % (about 1.3 times the measured maxima) and order >= 1.5;
//! staircase order between 0.7 and 1.2 with the R1 = 32 error above 0.9 %; fine re-voxelization below 0.18 % at
//! R1 = 16 and 0.05 % at R1 = 32 (both previous values fail these); torque balance within 0.05 %.
//!
//! Skipped visibly (`OMP-SKIP` line) when no compute device is present; `OMP_REQUIRE_LBM=1` turns the skip into a
//! failure. Run: about 25 s in release mode (the fine re-voxelization at R1 = 32 takes 17 s).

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

fn order(e_coarse: f64, e_fine: f64, ratio: f64) -> f64 {
    (e_coarse / e_fine).ln() / ratio.ln()
}

#[test]
fn ibb_couette_torque_converges_with_rotating_wall() {
    if !require_device("ibb_couette_torque_converges_with_rotating_wall") {
        return;
    }
    let radii = [8_usize, 16, 32];
    let bounds = [0.0030, 0.0012, 0.0004];
    let mut mean_ibb = Vec::new();
    let mut mean_stair = Vec::new();
    for (&r1, &bound) in radii.iter().zip(&bounds) {
        let (ei, eo, bal) = couette(r1, true, None);
        assert!(
            ei.abs() < bound && eo.abs() < bound,
            "interpolated walls, R1 = {r1}: torque errors {:+.3} / {:+.3} % (bound {:.2} %)",
            100.0 * ei,
            100.0 * eo,
            100.0 * bound
        );
        assert!(bal.abs() < 5e-4, "interpolated walls, R1 = {r1}: torque balance {:+.3} %", 100.0 * bal);
        mean_ibb.push(0.5 * (ei.abs() + eo.abs()));
        let (si, so, sbal) = couette(r1, false, None);
        assert!(sbal.abs() < 5e-4, "staircase walls, R1 = {r1}: torque balance {:+.3} %", 100.0 * sbal);
        mean_stair.push(0.5 * (si.abs() + so.abs()));
    }
    let o_ibb = order(mean_ibb[0], mean_ibb[2], 4.0);
    let o_stair = order(mean_stair[0], mean_stair[2], 4.0);
    assert!(o_ibb >= 1.5, "interpolated walls: observed order {o_ibb:.2} from R1 = 8 to 32 ({mean_ibb:?})");
    assert!(
        (0.7..=1.2).contains(&o_stair),
        "staircase walls: observed order {o_stair:.2} from R1 = 8 to 32 ({mean_stair:?})"
    );
    assert!(mean_stair[2] > 0.009, "staircase walls: R1 = 32 error {:.3} % below 0.9 %", 100.0 * mean_stair[2]);

    // re-voxelization every 10 steps: covered / uncovered cells must not add a spurious angular impulse
    for (r1, bound) in [(16_usize, 0.0018), (32, 0.0005)] {
        let (ei, eo, bal) = couette(r1, true, Some(10));
        assert!(
            ei.abs() < bound && eo.abs() < bound,
            "interpolated walls re-voxelized every 10 steps, R1 = {r1}: torque errors {:+.3} / {:+.3} % (bound {:.2} %)",
            100.0 * ei,
            100.0 * eo,
            100.0 * bound
        );
        assert!(bal.abs() < 5e-4, "re-voxelized every 10 steps, R1 = {r1}: torque balance {:+.3} %", 100.0 * bal);
    }
}
