//! Static refinement levels (`LEVEL`): a box of the lattice at half the cell size and half the time step, coupled
//! cell-centred with the complete non-equilibrium populations rescaled between the levels.
//!
//! Cases and measured values (protocol client, FP32 unless stated):
//! * uniform state: a flow at rest stays exactly at rest; an oblique uniform flow (0.05, 0.02) through a periodic
//!   48 x 48 box with an 18 x 26 level deviates by at most 1.3e-6 after 400 steps (FP32 rounding of the transfer,
//!   which a periodic box does not damp; D3Q19 with (0.05, 0.02, 0.01): 1.3e-6);
//! * force-driven channel (tau = 0.8, centre velocity U = 0.1, walls on the y faces, periodic along x) with a
//!   refined square in the middle: the steady velocity varies along a line across the level face by 3.90e-3 U
//!   (width H = 16) and 9.76e-4 U (H = 32), second order; the error against the parabola is at or below that of
//!   the uniform lattice (5.89e-3 against 5.94e-3, 1.45e-3 against 1.48e-3; it is the halfway-wall slip of BGK);
//!   D3Q19 with the level spanning the periodic z axis gives the same jump (3.90e-3 at H = 16);
//! * mass on that channel: the transfer between the levels loses -4.1e-8 (H = 16) and -4.7e-9 (H = 32) of the
//!   total mass per step (third order), which the conservation correction puts back (`removed` of `LEVEL STATS`);
//!   the composite mass then changes by -9e-12 and -7e-12 of itself per step from `START` (FP32 rounding; the
//!   uniform lattice: 0 to 1e-11), D3Q19 -8e-12;
//! * lid-driven cavity (64 x 64, lid 0.05, nu = 0.02) with a staircase cylinder on a level in its centre: the mass
//!   changes per step by 1e-11 or less of itself after the start, with or without the level (the moving lid's own
//!   rounding), against 1.4e-9 without the correction;
//! * impulsively started Couette flow (moving wall at y = H + 1, U = 0.05, tau = 0.8) with a level that spans the
//!   periodic x axis over the middle half of the gap, against the Fourier series at t = 0.1 H^2 / nu: max error / U
//!   2.79e-3, 6.46e-4, 1.71e-4 at H = 16, 32, 64 (orders 2.11, 1.92), below the uniform lattice (3.64e-3, 9.17e-4,
//!   2.37e-4);
//! * uniform acceleration across the level (48 x 48 periodic box): constant force (2.5e-4, 1e-4) from rest, max
//!   deviation from uniform 1.4e-6 / 3.8e-6 after 100 / 200 steps; `STARTUP ramp=400` towards INITFLOW
//!   (0.05, 0.02[, 0.01]) at most 2.8e-6 (D2Q9) and 3.4e-6 (D3Q19) during and after the ramp;
//! * hydrostatic start (`STARTUP hydro=1`) between walls with a level off the centre: max |u| after 50 steps
//!   1.49e-4 against 1.42e-4 without the level (the residual of the start itself);
//! * a lattice the levels do not support (thermal, a level closer than three cells to a wall) runs without them
//!   (`LEVELS 0`); `SAVE` / `RESTORE` include the level (probes after a restore equal a straight run bit for bit).
//!
//! Tolerances: uniform state 6e-6 (rest: exact); jump order >= 1.8 and error <= 1.02 x uniform; channel mass change
//! below 5e-11 per step (5e-5 over 1e6 steps) with a correction of 2.5e-8 to 6e-8 per step at H = 16 that falls by
//! at least 6 to H = 32; cavity mass change within 5e-11 per step of the lattice without the level; Couette error
//! <= uniform and order >= 1.8 from H = 16 to 64.
//! Uniform acceleration 6e-6; hydrostatic start 1.2 x the lattice without the level + 1e-5.
//!
//! Skipped visibly (`OMP-SKIP` line) when no compute device is present; `OMP_REQUIRE_LBM=1` turns the skip into a
//! failure. Run: about 40 s in release mode.

mod common;

use common::*;

fn levels_line(reply: &[String]) -> (usize, f64) {
    let line = reply.iter().find(|l| l.starts_with("LEVELS ")).expect("LEVELS line");
    let v: Vec<&str> = line.split_whitespace().collect();
    (v[1].parse().expect("level count"), v[2].parse().expect("mass"))
}

/// `removed` of the first `LEVEL` line (0 without one).
fn level_removed(reply: &[String]) -> f64 {
    reply
        .iter()
        .find(|l| l.starts_with("LEVEL "))
        .and_then(|l| l.split_whitespace().last().and_then(|v| v.parse().ok()))
        .unwrap_or(0.0)
}

/// Max deviation of the probes from a uniform state `(1, u)` after `steps` steps.
fn uniform_deviation(three_d: bool, u: [f64; 3], steps: u64) -> f64 {
    let (n, nz) = (48, if three_d { 24 } else { 1 });
    let lattice = if three_d { "D3Q19" } else { "D2Q9" };
    let mut cli = Lbm::spawn();
    cli.send(&format!("INIT {n} {n} {nz} 0.02 0 0 0 0 0 -1 lattice={lattice} fp=FP32 thermal=0 les=0"));
    cli.send(&format!("INITFLOW {} {} {} 1", u[0], u[1], u[2]));
    let (z0, z1) = if three_d { (6, 18) } else { (0, 1) };
    cli.send(&format!("LEVEL 12 10 {z0} 30 36 {z1}"));
    let zc = if three_d { 12.3 } else { 0.5 };
    let pts: Vec<[f64; 3]> =
        (0..16).flat_map(|j| (0..16).map(move |i| [3.0 * i as f64 + 0.5, 3.0 * j as f64 + 0.5, zc])).collect();
    let flat: Vec<f32> = pts.iter().flat_map(|p| p.iter().map(|&v| v as f32)).collect();
    cli.send_payload(&format!("PROBES {}", pts.len()), &flat);
    cli.send("START");
    let reply = cli.send(&format!("STEP {steps} {steps} 0"));
    assert_eq!(levels_line(&cli.send("LEVEL STATS")).0, 1, "the level must be active");
    cli.quit();
    (0..pts.len())
        .map(|i| {
            let p = probe(&reply, i);
            (p[0] - 1.0).abs().max((p[1] - u[0]).abs()).max((p[2] - u[1]).abs()).max((p[3] - u[2]).abs())
        })
        .fold(0.0, f64::max)
}

#[test]
fn refine_uniform_state() {
    if !require_device("refine_uniform_state") {
        return;
    }
    let rest = uniform_deviation(false, [0.0; 3], 100);
    assert_eq!(rest, 0.0, "a flow at rest must stay at rest");
    let d2 = uniform_deviation(false, [0.05, 0.02, 0.0], 400);
    let d3 = uniform_deviation(true, [0.05, 0.02, 0.01], 400);
    eprintln!("uniform state: max deviation 2D {d2:.3e}, 3D {d3:.3e}");
    assert!(d2 < 6e-6 && d3 < 6e-6, "uniform flow not kept: {d2:.3e} (2D), {d3:.3e} (3D)");
}

struct Channel {
    /// Max variation of ux along the lines across the level face, over U.
    jump: f64,
    /// Max error against the parabola, over U.
    err: f64,
    /// Relative change of the composite mass per step.
    drift: f64,
    /// Mass taken out by the conservation correction, relative to the mass, per step.
    removed: f64,
    active: bool,
}

/// Steady force-driven channel of width `h` with a refined square in the middle (or none).
fn channel(h: usize, level: bool, three_d: bool) -> Channel {
    const TAU: f64 = 0.8;
    const U: f64 = 0.1;
    let nu = (TAU - 0.5) / 3.0;
    let g = 8.0 * nu * U / (h * h) as f64;
    let (nx, ny, nz) = (2 * h, h + 2, if three_d { 8 } else { 1 });
    let lattice = if three_d { "D3Q19" } else { "D2Q9" };
    let mut cli = Lbm::spawn();
    cli.send(&format!("INIT {nx} {ny} {nz} {nu:.8e} {g:.8e} 0 0 0 0 -1 lattice={lattice} fp=FP32 thermal=0 les=0"));
    for f in ["y0", "y1"] {
        cli.send(&format!("BOUNDARY {f} wall 0 0 0 1 1"));
    }
    let (lo, hi) = (h / 4 + 1, 3 * h / 4 + 1);
    if level {
        cli.send(&format!("LEVEL {} {lo} 0 {} {hi} {nz}", h / 2, 3 * h / 2));
    }
    let zc = if three_d { nz as f64 / 2.0 + 0.3 } else { 0.5 };
    let ys: Vec<f64> = (0..7).map(|k| lo as f64 + 0.5 + k as f64 * (hi - lo - 1) as f64 / 6.0).collect();
    let xs: Vec<f64> = (0..17).map(|k| (h / 2) as f64 - 2.0 + 0.25 * k as f64).collect();
    let pts: Vec<[f64; 3]> = ys.iter().flat_map(|&y| xs.iter().map(move |&x| [x, y, zc])).collect();
    let flat: Vec<f32> = pts.iter().flat_map(|p| p.iter().map(|&v| v as f32)).collect();
    cli.send_payload(&format!("PROBES {}", pts.len()), &flat);
    cli.send("START");
    let steps = (4.0 * (h * h) as f64 / nu) as u64;
    let block = 1000_u64.max(steps / 4);
    let (active, m0) = levels_line(&cli.send("LEVEL STATS"));
    let mut done = 0;
    let mut reply = Vec::new();
    while done < steps {
        reply = cli.send(&format!("STEP {block} {block} 0"));
        done += block;
    }
    let stats = cli.send("LEVEL STATS");
    let (_, m1) = levels_line(&stats);
    cli.quit();
    let ua = |y: f64| g / (2.0 * nu) * (y - 1.0) * (h as f64 + 1.0 - y);
    let ux: Vec<f64> = (0..pts.len()).map(|i| probe(&reply, i)[1]).collect();
    let jump = ux
        .chunks(xs.len())
        .map(|row| row.iter().cloned().fold(f64::MIN, f64::max) - row.iter().cloned().fold(f64::MAX, f64::min))
        .fold(0.0, f64::max)
        / U;
    let err = pts.iter().zip(&ux).map(|(p, u)| (u - ua(p[1])).abs()).fold(0.0, f64::max) / U;
    let per = |m: f64| m / m0 / done as f64;
    Channel { jump, err, drift: per(m1 - m0), removed: per(level_removed(&stats)), active: active == 1 }
}

#[test]
fn refine_poiseuille_patch() {
    if !require_device("refine_poiseuille_patch") {
        return;
    }
    let mut jumps = Vec::new();
    for h in [16, 32] {
        let (uni, lev) = (channel(h, false, false), channel(h, true, false));
        eprintln!(
            "channel H = {h}: jump {:.3e}, error {:.3e} (uniform {:.3e})",
            lev.jump, lev.err, uni.err
        );
        assert!(lev.active, "the level must be active at H = {h}");
        assert!(lev.err <= 1.02 * uni.err, "refined channel error {:.3e} above the uniform {:.3e}", lev.err, uni.err);
        jumps.push(lev.jump);
    }
    let order = (jumps[0] / jumps[1]).log2();
    assert!(order >= 1.8, "interface jump order {order:.2} ({:.3e}, {:.3e})", jumps[0], jumps[1]);
    let d3 = channel(16, true, true);
    eprintln!("channel D3Q19 H = 16: jump {:.3e}", d3.jump);
    assert!(
        d3.active && (d3.jump - jumps[0]).abs() < 0.05 * jumps[0],
        "3D jump {:.3e} against 2D {:.3e}",
        d3.jump,
        jumps[0]
    );
}

#[test]
fn refine_mass_conservation() {
    if !require_device("refine_mass_conservation") {
        return;
    }
    let (a, b) = (channel(16, true, false), channel(32, true, false));
    eprintln!(
        "channel mass change per step: {:+.2e} (H = 16), {:+.2e} (H = 32); correction {:+.2e}, {:+.2e}",
        a.drift, b.drift, a.removed, b.removed
    );
    assert!(a.drift.abs() < 5e-11 && b.drift.abs() < 5e-11, "mass change per step {:.2e}, {:.2e}", a.drift, b.drift);
    assert!(-6e-8 < a.removed && a.removed < -2.5e-8, "correction per step {:.2e} at H = 16", a.removed);
    let (ra, rb) = (a.removed, b.removed);
    assert!(ra.abs() >= 6.0 * rb.abs(), "transfer loss does not converge: {ra:.2e} -> {rb:.2e}");
    let (uni, lev) = (cavity(false), cavity(true));
    eprintln!("cavity mass change per step: {lev:+.2e} with the level, {uni:+.2e} without");
    assert!((lev - uni).abs() < 5e-11, "cavity mass change per step {lev:.2e} against {uni:.2e} without the level");
}

/// Lid-driven cavity with a staircase cylinder in its centre, with or without a level around it: relative change of
/// the composite mass per step over 30000 steps after 10000 steps of start-up.
fn cavity(level: bool) -> f64 {
    let n = 64;
    let mut cli = Lbm::spawn();
    cli.send(&format!("INIT {n} {n} 1 0.02 0 0 0 0 0 -1 lattice=D2Q9 fp=FP32 thermal=0 ibb=0"));
    for f in ["x0", "x1", "y0"] {
        cli.send(&format!("BOUNDARY {f} wall 0 0 0 1 1"));
    }
    cli.send("BOUNDARY y1 wall 0.05 0 0 1 1");
    cli.send_header_payload("OBJECT 0 poly 0", "POLY 256", &circle_poly(6.4, 256));
    cli.send("POSE 0 32.13 31.79 0.5 1 0 0 0 0 0 0 0 0 0");
    if level {
        cli.send("LEVEL 16 16 0 48 48 1");
    }
    cli.send("START");
    cli.send("STEP 10000 10000 0");
    let (active, m0) = levels_line(&cli.send("LEVEL STATS"));
    assert_eq!(active, usize::from(level), "level state");
    cli.send("STEP 30000 30000 0");
    let (_, m1) = levels_line(&cli.send("LEVEL STATS"));
    cli.quit();
    (m1 - m0) / m0 / 30000.0
}

/// Velocity of impulsively started Couette flow (wall at eta = 1 moving with `u`) at `eta = (y - 1) / h`.
fn couette_series(eta: f64, t: f64, nu: f64, h: f64, u: f64) -> f64 {
    let mut s = eta;
    for n in 1..400 {
        let k = n as f64 * std::f64::consts::PI;
        let sign = if n % 2 == 1 { 1.0 } else { -1.0 };
        s -= 2.0 * sign / k * (k * eta).sin() * (-k * k * nu * t / (h * h)).exp();
    }
    u * s
}

fn couette(h: usize, level: bool) -> f64 {
    const TAU: f64 = 0.8;
    const U: f64 = 0.05;
    let nu = (TAU - 0.5) / 3.0;
    let (nx, ny) = (8, h + 2);
    let mut cli = Lbm::spawn();
    cli.send(&format!("INIT {nx} {ny} 1 {nu:.8e} 0 0 0 0 0 -1 lattice=D2Q9 fp=FP32 thermal=0"));
    cli.send("BOUNDARY y0 wall 0 0 0 1 1");
    cli.send(&format!("BOUNDARY y1 wall {U} 0 0 1 1"));
    if level {
        cli.send(&format!("LEVEL 0 {} 0 {nx} {} 1", h / 4 + 1, 3 * h / 4 + 1));
    }
    let ys: Vec<f64> = (0..33).map(|k| 1.5 + k as f64 * (h - 1) as f64 / 32.0).collect();
    let flat: Vec<f32> = ys.iter().flat_map(|&y| [3.3_f32, y as f32, 0.5]).collect();
    cli.send_payload(&format!("PROBES {}", ys.len()), &flat);
    cli.send("START");
    let t = (0.1 * (h * h) as f64 / nu).round() as u64;
    let reply = cli.send(&format!("STEP {t} {t} 0"));
    if level {
        assert_eq!(levels_line(&cli.send("LEVEL STATS")).0, 1, "the level must be active");
    }
    cli.quit();
    ys.iter()
        .enumerate()
        .map(|(i, &y)| (probe(&reply, i)[1] - couette_series((y - 1.0) / h as f64, t as f64, nu, h as f64, U)).abs())
        .fold(0.0, f64::max)
        / U
}

#[test]
fn refine_couette_startup_band() {
    if !require_device("refine_couette_startup_band") {
        return;
    }
    let mut errs = Vec::new();
    for h in [16, 32, 64] {
        let (uni, lev) = (couette(h, false), couette(h, true));
        eprintln!("Couette H = {h}: error {lev:.3e} (uniform {uni:.3e})");
        assert!(lev <= uni, "refined Couette error {lev:.3e} above the uniform {uni:.3e} at H = {h}");
        errs.push(lev);
    }
    let order = (errs[0] / errs[2]).log2() / 2.0;
    assert!(order >= 1.8, "Couette order {order:.2}");
}

#[test]
fn refine_fallbacks_and_save() {
    if !require_device("refine_fallbacks_and_save") {
        return;
    }
    // thermal lattice and a level next to a wall: the refinement is off
    for (init, faces, level) in [
        ("INIT 48 48 1 0.1 0 0 0 0.01 0 -1 lattice=D2Q9 fp=FP32 thermal=1", false, "LEVEL 12 12 0 30 30 1"),
        ("INIT 48 48 1 0.1 0 0 0 0 0 -1 lattice=D2Q9 fp=FP32 thermal=0", true, "LEVEL 12 2 0 30 30 1"),
    ] {
        let mut cli = Lbm::spawn();
        cli.send(init);
        if faces {
            cli.send("BOUNDARY y0 wall 0 0 0 1 1");
            cli.send("BOUNDARY y1 wall 0 0 0 1 1");
        }
        cli.send(level);
        cli.send("START");
        cli.send("STEP 10 10 0");
        assert_eq!(levels_line(&cli.send("LEVEL STATS")).0, 0, "`{level}` must be off on `{init}`");
        cli.quit();
    }
    // SAVE / RESTORE include the level
    let run = |restore: bool| {
        let mut cli = Lbm::spawn();
        cli.send("INIT 8 34 1 0.1 0 0 0 0 0 -1 lattice=D2Q9 fp=FP32 thermal=0");
        cli.send("BOUNDARY y0 wall 0 0 0 1 1");
        cli.send("BOUNDARY y1 wall 0.05 0 0 1 1");
        cli.send("LEVEL 0 9 0 8 25 1");
        cli.send_payload("PROBES 3", &[3.3, 12.2, 0.5, 3.3, 20.7, 0.5, 3.3, 28.0, 0.5]);
        cli.send("START");
        cli.send("STEP 300 300 0");
        if restore {
            cli.send("SAVE");
            cli.send("STEP 500 500 0");
            cli.send("RESTORE");
        }
        let reply = cli.send("STEP 300 300 0");
        cli.quit();
        (0..3).map(|i| probe(&reply, i)).collect::<Vec<_>>()
    };
    assert_eq!(run(false), run(true), "probes after RESTORE differ from a straight run");
}

/// Max deviation of the probes from their mean over a periodic box with a level, at each of the `checks` steps:
/// `force` is the `INIT` volume force, `startup` an optional `STARTUP` line and `u0` the `INITFLOW` velocity.
fn acceleration_deviation(
    three_d: bool,
    force: [f64; 3],
    startup: Option<&str>,
    u0: [f64; 3],
    checks: &[u64],
) -> Vec<f64> {
    let (n, nz) = (48, if three_d { 24 } else { 1 });
    let lattice = if three_d { "D3Q19" } else { "D2Q9" };
    let mut cli = Lbm::spawn();
    cli.send(&format!(
        "INIT {n} {n} {nz} 0.02 {:e} {:e} {:e} 0 0 -1 lattice={lattice} fp=FP32 thermal=0 les=0",
        force[0], force[1], force[2]
    ));
    cli.send(&format!("INITFLOW {} {} {} 1", u0[0], u0[1], u0[2]));
    if let Some(s) = startup {
        cli.send(s);
    }
    let (z0, z1) = if three_d { (6, 18) } else { (0, 1) };
    cli.send(&format!("LEVEL 12 10 {z0} 30 36 {z1}"));
    let zc = if three_d { 12.3 } else { 0.5 };
    let pts: Vec<[f64; 3]> =
        (0..16).flat_map(|j| (0..16).map(move |i| [3.0 * i as f64 + 0.5, 3.0 * j as f64 + 0.5, zc])).collect();
    let flat: Vec<f32> = pts.iter().flat_map(|p| p.iter().map(|&v| v as f32)).collect();
    cli.send_payload(&format!("PROBES {}", pts.len()), &flat);
    cli.send("START");
    let mut t = 0;
    let mut dev = Vec::new();
    for &c in checks {
        let reply = cli.send(&format!("STEP {} {} 0", c - t, c - t));
        t = c;
        let p: Vec<[f64; 4]> = (0..pts.len()).map(|i| probe(&reply, i)).collect();
        let mean: [f64; 4] = [0, 1, 2, 3].map(|k| p.iter().map(|v| v[k]).sum::<f64>() / p.len() as f64);
        dev.push(p.iter().flat_map(|v| (0..4).map(move |k| (v[k] - mean[k]).abs())).fold(0.0, f64::max));
    }
    assert_eq!(levels_line(&cli.send("LEVEL STATS")).0, 1, "the level must be active");
    cli.quit();
    dev
}

#[test]
fn refine_uniform_acceleration() {
    if !require_device("refine_uniform_acceleration") {
        return;
    }
    // a fluid accelerated uniformly (constant INIT force, or the frame acceleration of the startup ramp towards
    // INITFLOW) stays uniform across the level to FP32 rounding
    let constant = acceleration_deviation(false, [2.5e-4, 1e-4, 0.0], None, [0.0; 3], &[100, 200]);
    let ramp2 =
        acceleration_deviation(false, [0.0; 3], Some("STARTUP ramp=400"), [0.05, 0.02, 0.0], &[100, 200, 300, 800]);
    let ramp3 =
        acceleration_deviation(true, [0.0; 3], Some("STARTUP ramp=400"), [0.05, 0.02, 0.01], &[100, 200, 300, 800]);
    eprintln!("uniform acceleration: constant force {constant:?}, ramp 2D {ramp2:?}, ramp 3D {ramp3:?}");
    for d in constant.iter().chain(&ramp2).chain(&ramp3) {
        assert!(*d < 6e-6, "uniform acceleration not kept across the level: {constant:?} {ramp2:?} {ramp3:?}");
    }
}

#[test]
fn refine_hydrostatic_start() {
    if !require_device("refine_hydrostatic_start") {
        return;
    }
    // fluid at rest under a vertical force between two walls, started hydrostatic, with a level off the centre (the
    // level's profile continues the lattice's): the residual flow is that of the lattice without the level
    let run = |level: bool| {
        let mut cli = Lbm::spawn();
        cli.send("INIT 48 48 1 0.05 0 -1e-4 0 0 0 -1 lattice=D2Q9 fp=FP32 thermal=0 les=0");
        cli.send("BOUNDARY y0 wall 0 0 0 1 1");
        cli.send("BOUNDARY y1 wall 0 0 0 1 1");
        cli.send("STARTUP hydro=1");
        if level {
            cli.send("LEVEL 12 6 0 30 26 1");
        }
        let pts: Vec<f32> = (0..15)
            .flat_map(|j| (0..16).flat_map(move |i| [3.0 * i as f32 + 0.5, 3.0 * j as f32 + 2.5, 0.5]))
            .collect();
        cli.send_payload("PROBES 240", &pts);
        cli.send("START");
        let reply = cli.send("STEP 50 50 0");
        assert_eq!(levels_line(&cli.send("LEVEL STATS")).0, usize::from(level), "level state");
        cli.quit();
        (0..240).map(|i| probe(&reply, i)).map(|p| p[1].abs().max(p[2].abs())).fold(0.0, f64::max)
    };
    let (plain, refined) = (run(false), run(true));
    eprintln!("hydrostatic start: max |u| after 50 steps {plain:.3e} without, {refined:.3e} with the level");
    assert!(
        refined < 1.2 * plain + 1e-5,
        "the level disturbs the hydrostatic start: {refined:.3e} against {plain:.3e}"
    );
}
