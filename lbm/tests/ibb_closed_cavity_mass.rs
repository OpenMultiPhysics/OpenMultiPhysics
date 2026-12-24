//! Mass conservation of curved-wall (interpolated bounce-back) links in a closed box.
//!
//! An interpolated link sets the population that a fluid cell receives from the wall by interpolation instead of
//! returning the population it sent, so each link adds or removes a little mass against halfway bounce-back; in a
//! box without far-field faces the sum accumulates. The helper takes the net mass the links added in each step
//! out of their fluid cells again, in equal shares and with each cell's velocity (an equilibrium of that mass),
//! which leaves the distribution of the reflections over the links unchanged. `IBB STATS` reports the mass taken
//! out since `START`.
//!
//! References: Bouzidi, Firdaouss and Lallemand, Phys. Fluids 13 (2001) 3452, for the links; the mass balance of a
//! closed box (no inflow, no outflow) for the check.
//!
//! Case: lid-driven cavity 64 x 64 (D2Q9, BGK, FP32, nu = 0.02, lid velocity 0.05 on y1, halfway walls on the other
//! faces) with a fixed 256-gon of radius 6.4 centred off the lattice nodes at (32.13, 31.79); 10000 steps of
//! start-up, then the mass change over 30000 steps. Measured (protocol client), per step and relative to the mass:
//! * curved-wall links: -4.9e-12 (before the correction +2.4e-8, 2.4 % over 1e6 steps); the correction takes out
//!   2.48e-8 per step;
//! * halfway walls: -4.2e-12 (exact bounce-back; the residual is FP32 rounding at the moving lid).
//!
//! Tolerances: mass change below 5e-11 per step with either wall; correction between 1e-8 and 5e-8 per step.
//!
//! Skipped visibly (`OMP-SKIP` line) when no compute device is present; `OMP_REQUIRE_LBM=1` turns the skip into a
//! failure. Run: about 10 s in release mode.

mod common;

use common::*;

/// `mass` of a `LEVELS` line (the fluid mass without levels).
fn mass(reply: &[String]) -> f64 {
    let line = reply.iter().find(|l| l.starts_with("LEVELS ")).expect("LEVELS line");
    line.split_whitespace().nth(2).and_then(|v| v.parse().ok()).expect("mass")
}

/// `removed` of the `IBB` line.
fn removed(reply: &[String]) -> f64 {
    let line = reply.iter().find(|l| l.starts_with("IBB ")).expect("IBB line");
    line.split_whitespace().nth(3).and_then(|v| v.parse().ok()).expect("removed")
}

/// Relative mass change per step and mass taken out by the correction per step, relative to the mass.
fn cavity(ibb: bool) -> (f64, f64) {
    let n = 64;
    let mut cli = Lbm::spawn();
    cli.send(&format!("INIT {n} {n} 1 0.02 0 0 0 0 0 -1 lattice=D2Q9 fp=FP32 thermal=0 ibb={}", u8::from(ibb)));
    for f in ["x0", "x1", "y0"] {
        cli.send(&format!("BOUNDARY {f} wall 0 0 0 1 1"));
    }
    cli.send("BOUNDARY y1 wall 0.05 0 0 1 1");
    cli.send_header_payload("OBJECT 0 poly 0", "POLY 256", &circle_poly(6.4, 256));
    cli.send("POSE 0 32.13 31.79 0.5 1 0 0 0 0 0 0 0 0 0");
    cli.send("START");
    cli.send("STEP 10000 10000 0");
    let (m0, r0) = (mass(&cli.send("LEVEL STATS")), removed(&cli.send("IBB STATS")));
    cli.send("STEP 30000 30000 0");
    let (m1, r1) = (mass(&cli.send("LEVEL STATS")), removed(&cli.send("IBB STATS")));
    cli.quit();
    ((m1 - m0) / m0 / 30000.0, (r1 - r0) / m0 / 30000.0)
}

#[test]
fn ibb_closed_cavity_conserves_mass() {
    if !require_device("ibb_closed_cavity_conserves_mass") {
        return;
    }
    let (dm, corr) = cavity(true);
    let (dm_half, _) = cavity(false);
    eprintln!("mass change per step: {dm:+.2e} (curved walls, correction {corr:+.2e}), {dm_half:+.2e} (halfway)");
    assert!(dm.abs() < 5e-11 && dm_half.abs() < 5e-11, "mass change per step {dm:.2e}, {dm_half:.2e}");
    assert!(1e-8 < corr.abs() && corr.abs() < 5e-8, "correction per step {corr:.2e}");
}
