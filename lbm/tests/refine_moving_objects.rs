//! Moving objects on a refinement level: an object inside a `LEVEL` box that moves (posed with a velocity before
//! `START`, or posed again after it) leaves the lattice and is re-voxelized, covered and refilled on the level only,
//! with the moving-wall term, curved-wall links and the impulse of each re-voxelization as on a uniform lattice.
//!
//! References: circular Couette flow between a rotating inner and a fixed outer cylinder, torque per unit depth
//! T = 4 pi mu Omega R1^2 R2^2 / (R2^2 - R1^2) (Landau & Lifshitz, *Fluid Mechanics*, section 18); Galilean
//! invariance of the momentum exchange (Wen, Zhang, Tu, Wang and Fang, J. Comput. Phys. 266 (2014) 161): a body that
//! moves with a uniform stream feels no force, and a towed body the drag of the same body held in a stream; the mass
//! of a closed box is constant.
//!
//! Cases and measured values (protocol client, D2Q9, BGK, FP32, curved-wall links):
//! * Couette: inner cylinder R1 = 8 cells turning at a rim speed of 0.02, outer cylinder R2 = 16 (a square block
//!   with a circular hole), both on a level over the whole gap (16 and 32 cells on the level), tau = 0.8 on the
//!   level, periodic 54 x 54 box, 6 (R2 - R1)^2 / nu steps. Torque / analytic: inner 1.00036, outer 1.00045; on the
//!   lattice alone 1.0079 and 1.0084. Mass change 4.0e-11 of the total per step.
//! * Co-moving: cylinder of radius 8 moving at u0 = 0.05 with fluid moving at u0 (`INITFLOW`) in a periodic
//!   128 x 64 box, tau = 0.56, a level over [0, 128) x [12, 52) (periodic in x), 8 blocks of 600 steps. Mean force
//!   over the last 4 blocks in units of rho u0^2 R: 4.2e-4 re-voxelized every step, 7.3e-3 every 4 steps (the stale
//!   wall distances between re-voxelizations, as on a uniform lattice of the level's resolution: 2.0e-3 every 2 and
//!   6.4e-3 every 8 of its steps). Mass change per step: -1.8e-11 and 1.2e-10 of the total.
//! * Towed against fixed: Re = 40, D = 8 cells (16 on the level), 60 D x 16 D box with far-field faces, a level
//!   over [15 D, 55 D) x [6 D, 10 D). The towed cylinder starts at 50 D and travels 30 D at 0.05; the fixed one sits
//!   at 26 D (the mean position of the towed one over the averaging window, the last 40 % of the run) in a stream
//!   of 0.05. Fixed C_D = 1.6400 (a uniform lattice with D = 16: 1.6393); towed / fixed - 1: -0.14 % re-voxelized
//!   every step, -0.36 % every 4 steps.
//! * Leaving the level: the towed cylinder with a level over [35 D, 55 D) comes within 3 cells of the level face at
//!   step 2260; the refinement goes off, the cylinder goes back onto the lattice and the run continues there
//!   (C_D 1.69 on the lattice with D = 8). The block in which this happens carries a transient of about 30 steps
//!   while the lattice rebuilds the boundary layer (block mean C_D 1.51).
//!
//! Tolerances: Couette torques within 2e-3 of the analytic value and below a quarter of the lattice's error; zero
//! force within 1e-3 (every step) and 1e-2 (every 4 steps) rho u0^2 R; mass change below 1e-9 of the total per step;
//! towed against fixed within 1 %; after leaving the level no level is active and C_D lies within 5 % of the fixed
//! value on the level.
//!
//! Skipped visibly (`OMP-SKIP` line) when no compute device is present; `OMP_REQUIRE_LBM=1` turns the skip into a
//! failure. Run: about 1 min in release mode.

mod common;

use common::*;
use std::f64::consts::PI;

/// `(number of active levels, composite mass)` of a `LEVEL STATS` reply.
fn levels(cli: &mut Lbm) -> (usize, f64) {
    let reply = cli.send("LEVEL STATS");
    let line = reply.iter().find(|l| l.starts_with("LEVELS ")).expect("LEVELS line missing");
    let v: Vec<&str> = line.split_whitespace().collect();
    (v[1].parse().expect("level count"), v[2].parse().expect("composite mass"))
}

/// Inner and outer torque of the Couette pair over the analytic value, and the mass change per step relative to
/// the total over the second half of the run.
fn couette(level: bool) -> (f64, f64, f64) {
    let (r1, r2, tau_f, ut) = (8.0_f64, 16.0_f64, 0.8_f64, 0.02_f64);
    let tau = 0.5 * (tau_f + 0.5);
    let nu = (tau - 0.5) / 3.0;
    let (l, m) = (r2 + 3.0, r2 + 7.0);
    let n = (2.0 * m).ceil() as usize + 8;
    let (cx, cy) = (n as f64 / 2.0 + 0.13, n as f64 / 2.0 + 0.29);
    let om = ut / r1;
    let nv = 256;
    let mut cli = Lbm::spawn();
    cli.send(&format!("INIT {n} {n} 1 {nu:.6e} 0 0 0 0 0 -1 lattice=D2Q9 fp=FP32 thermal=0 ibb=1"));
    for f in ["x0", "x1", "y0", "y1"] {
        cli.send(&format!("BOUNDARY {f} periodic 0 0 0 1 1"));
    }
    if level {
        let (lo, hi) = ((cx - m).floor() as usize, (cx + m).ceil() as usize);
        cli.send(&format!("LEVEL {lo} {lo} 0 {hi} {hi} 1"));
    }
    cli.send_header_payload("OBJECT 0 poly 0", &format!("POLY {nv}"), &circle_poly(r1, nv));
    // square block of half-width l with a circular hole of radius r2 (slit polygon, hole clockwise)
    let mut outer = vec![l, 0.0, l, l, -l, l, -l, -l, l, -l, l, 0.0, r2, 0.0];
    for k in 1..nv {
        let a = -2.0 * PI * k as f64 / nv as f64;
        outer.extend([r2 * a.cos(), r2 * a.sin()]);
    }
    outer.extend([r2, 0.0]);
    let outer: Vec<f32> = outer.iter().map(|&v| v as f32).collect();
    cli.send_header_payload("OBJECT 1 poly 0", &format!("POLY {}", outer.len() / 2), &outer);
    cli.send(&format!("POSE 0 {cx} {cy} 0.5 1 0 0 0 0 0 0 0 0 {om:.6e}"));
    cli.send(&format!("POSE 1 {cx} {cy} 0.5 1 0 0 0 0 0 0 0 0 0"));
    cli.send("START");
    let steps = (6.0 * (r2 - r1).powi(2) / nu) as u64;
    let chunk = steps / 10;
    let mut reply = Vec::new();
    let mut m_half = 0.0;
    for k in 0..10 {
        reply = cli.send(&format!("STEP {chunk} {chunk} 0"));
        if k == 4 {
            m_half = levels(&mut cli).1;
        }
    }
    let (n_lv, m_end) = levels(&mut cli);
    cli.quit();
    assert_eq!(n_lv, usize::from(level), "active levels at the end of the Couette run");
    let t_an = 4.0 * PI * nu * om * r1 * r1 * r2 * r2 / (r2 * r2 - r1 * r1);
    let (ti, to) = (force(&reply, 0)[5], force(&reply, 1)[5]);
    (-ti / t_an, to / t_an, (m_end - m_half) / (5 * chunk) as f64 / m_end)
}

#[test]
fn refine_rotating_couette_on_level() {
    if !require_device("refine_rotating_couette_on_level") {
        return;
    }
    let (ci, co, _) = couette(false);
    let (li, lo, dm) = couette(true);
    eprintln!("Couette torque / analytic: lattice {ci:.5} {co:.5}, level {li:.5} {lo:.5}, mass {dm:.2e} per step");
    for (name, lv, coarse) in [("inner", li, ci), ("outer", lo, co)] {
        assert!((lv - 1.0).abs() < 2e-3, "{name} torque on the level {lv:.5} of the analytic value");
        assert!(
            (lv - 1.0).abs() < 0.25 * (coarse - 1.0).abs(),
            "{name} torque on the level {lv:.5} not closer to the analytic value than the lattice's {coarse:.5}"
        );
    }
    assert!(dm.abs() < 1e-9, "mass change {dm:.2e} of the total per step");
}

/// Mean force over the second half of the run in units of rho u0^2 R and the mass change per step relative to the
/// total, for a cylinder moving with the fluid on a level.
fn co_moving(revox: u32) -> (f64, f64) {
    let (r, n, u0, tau) = (8.0_f64, 128_usize, 0.05_f64, 0.56_f64);
    let nu = (tau - 0.5) / 3.0;
    let mut cli = Lbm::spawn();
    cli.send(&format!("INIT {n} {} 1 {nu:.6e} 0 0 0 0 0 -1 lattice=D2Q9 fp=FP32 thermal=0 ibb=1", n / 2));
    for f in ["x0", "x1", "y0", "y1"] {
        cli.send(&format!("BOUNDARY {f} periodic 0 0 0 1 1"));
    }
    cli.send(&format!("LEVEL 0 12 0 {n} 52 1"));
    cli.send_header_payload("OBJECT 0 poly 0", "POLY 256", &circle_poly(r, 256));
    let (x, y) = (n as f64 / 2.0 + 0.17, n as f64 / 4.0 + 0.41);
    cli.send(&format!("POSE 0 {x} {y} 0.5 1 0 0 0 {u0:e} 0 0 0 0 0"));
    cli.send(&format!("INITFLOW {u0:e} 0 0 1"));
    cli.send("START");
    let (blocks, block) = (8, 600);
    let mut fx = Vec::new();
    let mut m_half = 0.0;
    for b in 0..blocks {
        fx.push(force(&cli.send(&format!("STEP {block} {revox} 0")), 0)[0]);
        if b + 1 == blocks / 2 {
            m_half = levels(&mut cli).1;
        }
    }
    let (n_lv, m_end) = levels(&mut cli);
    cli.quit();
    assert_eq!(n_lv, 1, "the level went off with the co-moving cylinder (re-voxelized every {revox})");
    let h = blocks / 2;
    let f = fx[h..].iter().sum::<f64>() / h as f64 / (u0 * u0 * r);
    (f, (m_end - m_half) / (h * block) as f64 / m_end)
}

#[test]
fn refine_co_moving_cylinder_feels_no_force() {
    if !require_device("refine_co_moving_cylinder_feels_no_force") {
        return;
    }
    for (revox, tol) in [(1, 1e-3), (4, 1e-2)] {
        let (f, dm) = co_moving(revox);
        eprintln!("co-moving on a level, re-voxelized every {revox}: F = {f:.3e} rho u0^2 R, mass {dm:.2e} per step");
        assert!(f.abs() < tol, "co-moving force {f:.3e} rho u0^2 R (re-voxelized every {revox}), limit {tol:e}");
        assert!(dm.abs() < 1e-9, "mass change {dm:.2e} of the total per step (re-voxelized every {revox})");
    }
}

/// Drag coefficient of the Re = 40 cylinder on a level over `[lx0 D, lx1 D)`, towed or fixed, and the number of
/// active levels at the end; with `last_block` the drag of the last block only, else the mean over the last 40 %.
fn drag(towed: bool, revox: u32, lx: [usize; 2], last_block: bool) -> (f64, usize) {
    let (d, re, u) = (8_usize, 40.0_f64, 0.05_f64);
    let (h, l) = (16 * d, 60 * d);
    let nu_f = u * (2 * d) as f64 / re;
    let tau = 0.5 * (3.0 * nu_f + 0.5 + 0.5);
    let nu = (tau - 0.5) / 3.0;
    let t_end = (30 * d) as f64 / u;
    let t_end = t_end as u64;
    let mut cli = Lbm::spawn();
    cli.send(&format!("INIT {l} {h} 1 {nu:.9e} 0 0 0 0 0 -1 lattice=D2Q9 fp=FP32 thermal=0 ibb=1"));
    let uin = if towed { 0.0 } else { u };
    for f in ["x0", "x1", "y0", "y1"] {
        cli.send(&format!("BOUNDARY {f} farfield {uin:e} 0 0 1 1"));
    }
    cli.send(&format!("LEVEL {} {} 0 {} {} 1", lx[0] * d, h / 2 - 2 * d, lx[1] * d, h / 2 + 2 * d));
    cli.send_header_payload("OBJECT 0 poly 0", "POLY 256", &circle_poly(d as f64 / 2.0, 256));
    let x0 = if towed { (l - 10 * d) as f64 } else { 26.0 * d as f64 };
    let y0 = h as f64 / 2.0 + 0.3;
    let vx = if towed { -u } else { 0.0 };
    cli.send(&format!("POSE 0 {x0} {y0} 0.5 1 0 0 0 {vx:e} 0 0 0 0 0"));
    if !towed {
        cli.send(&format!("INITFLOW {u:e} 0 0 1"));
    }
    cli.send("START");
    let block = 160;
    let (mut done, mut s, mut ns, mut last) = (0_u64, 0.0, 0_u64, 0.0);
    while done < t_end {
        let k = block.min(t_end - done);
        if towed {
            cli.send(&format!("POSE 0 {} {y0} 0.5 1 0 0 0 {vx:e} 0 0 0 0 0", x0 + vx * done as f64));
        }
        let fx = force(&cli.send(&format!("STEP {k} {revox} 0")), 0)[0];
        done += k;
        last = fx;
        if done as f64 > 0.6 * t_end as f64 {
            s += fx * k as f64;
            ns += k;
        }
    }
    let n_lv = levels(&mut cli).0;
    cli.quit();
    let f = if last_block { last } else { s / ns as f64 };
    (2.0 * f.abs() / (u * u * d as f64), n_lv)
}

#[test]
fn refine_towed_cylinder_on_level_matches_fixed() {
    if !require_device("refine_towed_cylinder_on_level_matches_fixed") {
        return;
    }
    let (fixed, n_fixed) = drag(false, 4, [15, 55], false);
    assert_eq!(n_fixed, 1, "the level went off with the fixed cylinder");
    for revox in [1, 4] {
        let (towed, n_lv) = drag(true, revox, [15, 55], false);
        eprintln!("Re 40 C_D on a level: fixed {fixed:.5}, towed {towed:.5} (re-voxelized every {revox})");
        assert_eq!(n_lv, 1, "the level went off with the towed cylinder (re-voxelized every {revox})");
        assert!(
            (towed / fixed - 1.0).abs() < 0.01,
            "towed C_D {towed:.5} against fixed {fixed:.5} (re-voxelized every {revox})"
        );
    }
    // a level the cylinder leaves: the refinement goes off and the run continues on the lattice
    let (left, n_lv) = drag(true, 4, [35, 55], true);
    eprintln!("Re 40 C_D after leaving the level: {left:.5}");
    assert_eq!(n_lv, 0, "the level is still active after the cylinder left it");
    assert!(
        (left / fixed - 1.0).abs() < 0.05,
        "C_D {left:.5} on the lattice after leaving the level, fixed {fixed:.5}"
    );
}
