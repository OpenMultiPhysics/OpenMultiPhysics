//! Galilean invariance of the force on a translating cylinder with curved-wall (interpolated bounce-back) links.
//!
//! The force on a body must not depend on the frame: a cylinder that moves with a uniform stream feels no force,
//! and a cylinder towed at -U through fluid at rest feels the drag of the same cylinder held in a stream U. A moving
//! object is re-voxelized every few steps; the momentum of the cells it covers and uncovers enters its force as an
//! impulse, measured as the change of the cell populations over a box around the object. On curved-wall links the
//! populations a fluid cell sends into the wall are reflected within the same step (the fluid cell holds the
//! reflection), so the copy left in the solid cell must not be counted a second time. Counting it made the impulse
//! and the mass settlement of every re-voxelization wrong: the towed cylinder had 7.7 % more drag than the fixed one
//! and the co-moving cylinder lost mass at every step.
//!
//! References: Wen, Zhang, Tu, Wang and Fang, J. Comput. Phys. 266 (2014) 161, for the Galilean-invariant momentum
//! exchange; the momentum balance of the fluid (no external force) for the zero-force case.
//!
//! Zero-force case: periodic 128 x 64 box, D2Q9, BGK, FP32, tau = 0.56, a 256-gon of radius 8 off the lattice
//! nodes moving at u0 = 0.05 along x in fluid that moves at u0 (`INITFLOW`), 9600 steps in 8 `STEP` blocks. Mean
//! force over the last 4 blocks, in units of rho u0^2 R, and fluid mass change per step over them (total mass
//! about 7990):
//! * curved-wall links, re-voxelized every step: +7.4e-6, -6.1e-8 (before the double-count correction -3.4e-2
//!   and -6.6e-3 per step);
//! * every 2 steps: -2.5e-6, -7.3e-8;
//! * every 4 steps: +1.43e-3, +1.2e-7; the links keep the wall distance of the last re-voxelization while the
//!   wall moves on, so they add mass against halfway bounce-back, which the mass correction of the links takes out
//!   again (without it the fluid gained 1.05e-3 per step and the force was +4.2e-4);
//! * every 8 steps: +4.9e-3, +1.7e-7 (without the mass correction +1.6e-3 and +3.8e-3 per step);
//! * halfway walls, every 1 / 4 / 8 steps: +4.4e-3 / +5.4e-3 / +6.0e-3 (the staircase residual), mass 5.6e-8 per
//!   step.
//!
//! Towed against fixed: Re = 40, D = 16 cells, height 16 D, U = 0.05, far-field faces on all sides. The towed
//! cylinder starts 10 D from the x1 face of a 60 D box and travels 30 D; the fixed cylinder sits 26 D from the
//! inflow face of a box of the same size (the mean position of the towed one over the averaging window, the last
//! 40 % of the run). Drag coefficient towed / fixed - 1:
//! * curved-wall links, re-voxelized every 1 / 4 / 8 steps: +0.30 % / -0.15 % / -0.22 % (D = 24: -0.11 %, D = 32:
//!   -0.27 % at 4 steps; before the double-count correction +7.73 %). The mass correction of the links does not run
//!   in a box with far-field faces (the mass the links change leaves through them); applied at the wall it gave
//!   +0.26 % / -0.46 % / -0.72 %;
//! * halfway walls, every 4 steps: +0.84 % (D = 24: +0.99 %, D = 32: +0.38 %).
//!
//! Tolerances: zero force with curved-wall links within 1e-4 (every step and every 2 steps), 2.5e-3 (every 4) and
//! 7.5e-3 (every 8) rho u0^2 R, with halfway walls 1e-2; fluid mass change below 1e-6 per step (1.3e-10 of the mass)
//! in every case; towed against fixed within 1 % (curved-wall links, every 1, 4 and 8 steps) and 2 % (halfway
//! walls).
//!
//! Skipped visibly (`OMP-SKIP` line) when no compute device is present; `OMP_REQUIRE_LBM=1` turns the skip into a
//! failure. Run: about 2 min in release mode.

mod common;

use common::*;

/// `[fluid mass, px, py, pz, pool mass, ...]` of a `BUDGET` reply.
fn budget(reply: &[String]) -> Vec<f64> {
    let line = reply.iter().find(|l| l.starts_with("BUDGET ")).expect("BUDGET line");
    line.split_whitespace().skip(1).map(|t| t.parse().expect("budget value")).collect()
}

/// Mean force along x over the last half of the run in units of rho u0^2 R, and the fluid mass change per step over
/// that half, for a cylinder that moves with a uniform stream.
fn co_moving(ibb: bool, revox: u64) -> (f64, f64) {
    let (n, r, u0, tau) = (128_usize, 8.0_f64, 0.05_f64, 0.56_f64);
    let (blocks, block) = (8_usize, 1200_u64);
    let nu = (tau - 0.5) / 3.0;
    let mut cli = Lbm::spawn();
    cli.send(&format!(
        "INIT {n} {} 1 {nu:.6e} 0 0 0 0 0 -1 lattice=D2Q9 fp=FP32 thermal=0 ibb={}",
        n / 2,
        u8::from(ibb)
    ));
    for f in ["x0", "x1", "y0", "y1"] {
        cli.send(&format!("BOUNDARY {f} periodic 0 0 0 1 1"));
    }
    cli.send_header_payload("OBJECT 0 poly 0", "POLY 256", &circle_poly(r, 256));
    cli.send(&format!("POSE 0 {} {} 0.5 1 0 0 0 {u0:e} 0 0 0 0 0", n as f64 / 2.0 + 0.17, n as f64 / 4.0 + 0.41));
    cli.send(&format!("INITFLOW {u0:e} 0 0 1"));
    cli.send("START");
    let mut fx = Vec::new();
    let mut m_half = 0.0;
    for b in 0..blocks {
        fx.push(force(&cli.send(&format!("STEP {block} {revox} 0")), 0)[0]);
        if b + 1 == blocks / 2 {
            m_half = budget(&cli.send("BUDGET"))[0];
        }
    }
    let m_end = budget(&cli.send("BUDGET"))[0];
    cli.quit();
    let h = blocks / 2;
    let mean = fx[h..].iter().sum::<f64>() / h as f64;
    (mean / (u0 * u0 * r), (m_end - m_half) / (h as f64 * block as f64))
}

/// Drag coefficient of a cylinder (D cells, Re = 40) towed at -U through fluid at rest (`towed`) or held in a stream
/// U, averaged over the last 40 % of 30 D / U steps, re-voxelized every `revox` steps.
fn drag(towed: bool, ibb: bool, revox: u64) -> f64 {
    let (d, re, u) = (16_usize, 40.0_f64, 0.05_f64);
    let (h, l) = (16 * d, 60 * d);
    let nu = u * d as f64 / re;
    let t_end = (30.0 * d as f64 / u) as u64;
    let block = 160_u64;
    let mut cli = Lbm::spawn();
    cli.send(&format!("INIT {l} {h} 1 {nu:.9e} 0 0 0 0 0 -1 lattice=D2Q9 fp=FP32 thermal=0 ibb={}", u8::from(ibb)));
    let u_in = if towed { 0.0 } else { u };
    for f in ["x0", "x1", "y0", "y1"] {
        cli.send(&format!("BOUNDARY {f} farfield {u_in:e} 0 0 1 1"));
    }
    cli.send_header_payload("OBJECT 0 poly 0", "POLY 256", &circle_poly(d as f64 / 2.0, 256));
    let x0 = if towed { (l - 10 * d) as f64 } else { 26.0 * d as f64 };
    let y0 = h as f64 / 2.0 + 0.3;
    let vx = if towed { -u } else { 0.0 };
    cli.send(&format!("POSE 0 {x0} {y0} 0.5 1 0 0 0 {vx:e} 0 0 0 0 0"));
    if !towed {
        cli.send(&format!("INITFLOW {u:e} 0 0 1"));
    }
    cli.send("START");
    let (mut done, mut sum, mut n_sum) = (0_u64, 0.0_f64, 0_u64);
    while done < t_end {
        let k = block.min(t_end - done);
        if towed {
            cli.send(&format!("POSE 0 {} {y0} 0.5 1 0 0 0 {vx:e} 0 0 0 0 0", x0 + vx * done as f64));
        }
        let fx = force(&cli.send(&format!("STEP {k} {revox} 0")), 0)[0];
        done += k;
        if done as f64 > 0.6 * t_end as f64 {
            sum += fx * k as f64;
            n_sum += k;
        }
    }
    cli.quit();
    2.0 * (sum / n_sum as f64).abs() / (u * u * d as f64)
}

#[test]
fn ibb_cylinder_moving_with_the_stream_feels_no_force() {
    if !require_device("ibb_cylinder_moving_with_the_stream_feels_no_force") {
        return;
    }
    let cases = [(true, 1_u64, 1e-4), (true, 2, 1e-4), (true, 4, 2.5e-3), (true, 8, 7.5e-3), (false, 4, 1e-2)];
    for (ibb, revox, tol) in cases {
        let (f, dm) = co_moving(ibb, revox);
        eprintln!("ibb = {ibb}, re-voxelized every {revox} steps: force {f:+.3e} rho u0^2 R, mass {dm:+.3e} per step");
        assert!(
            f.abs() < tol,
            "ibb = {ibb}, re-voxelized every {revox} steps: mean force {f:+.3e} rho u0^2 R (tolerance {tol:.1e})"
        );
        assert!(dm.abs() < 1e-6, "ibb = {ibb}, re-voxelized every {revox} steps: mass change {dm:+.3e} per step");
    }
}

#[test]
fn ibb_towed_cylinder_drag_matches_the_fixed_cylinder_in_a_stream() {
    if !require_device("ibb_towed_cylinder_drag_matches_the_fixed_cylinder_in_a_stream") {
        return;
    }
    let fixed = [drag(false, true, 4), drag(false, false, 4)];
    for (ibb, revox, tol) in [(true, 1_u64, 0.01), (true, 4, 0.01), (true, 8, 0.01), (false, 4, 0.02)] {
        // the fixed cylinder does not move: its links are the same at every re-voxelization interval
        let cd_fixed = fixed[usize::from(!ibb)];
        let cd_towed = drag(true, ibb, revox);
        let rel = cd_towed / cd_fixed - 1.0;
        eprintln!("ibb = {ibb}, every {revox} steps: towed Cd {cd_towed:.4}, fixed {cd_fixed:.4}");
        assert!(
            rel.abs() < tol,
            "ibb = {ibb}, every {revox} steps: towed Cd {cd_towed:.4} against fixed {cd_fixed:.4} ({:+.2} %, \
             tolerance {:.0} %)",
            100.0 * rel,
            100.0 * tol
        );
    }
}
