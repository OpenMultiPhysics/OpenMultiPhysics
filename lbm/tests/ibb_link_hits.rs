//! Every fluid-object link of a curved-wall object carries the exact wall distance, also where the voxelized
//! surface (built from the geometry shifted by a fixed sub-cell offset that keeps faces off the cell-centre rays)
//! and the exact surface lie on different sides of a node.
//!
//! Case: Schaefer-Turek 2D-1 channel (H = 0.41 m, L = 2.2 m, cylinder of diameter 0.1 m as a 96-gon centred
//! 0.2 m from the inlet and 0.005 m below the channel centre line, plus a shift `s` cells), K cells across the
//! height, walls on the y faces, parabolic inflow of mean 0.2 m/s (Re 20; peak lattice velocity 0.03), started
//! through `STARTUP ramp` over 3 s (about eight acoustic transits of the channel) and run to 30 s. Reference
//! (Schaefer & Turek, *Notes Numer. Fluid Mech.* 52, 1996): C_D = 5.5795, C_L = 0.010619.
//!
//! Measured (protocol client, D2Q9, FP32):
//! * K = 61, s = -0.45: 144 links and 0 fallbacks (before: 140 links reported, 4 links of one node that the
//!   offset geometry voxelized solid just outside the exact surface had no intersection and were applied as
//!   halfway links unseen, lift -0.072). Over K = 41..170 at s = -0.45 such nodes occur at 23 values of K; all
//!   their links now have a wall distance and no K reports a fallback.
//! * C_L at s = 0: K = 149 0.00576 (before -0.01080), K = 130 0.01122 (before -0.00791); C_D 5.6064 and 5.6059.
//!   The remaining scatter of C_L with the placement (about 8 / N^2 at N cells per diameter) is the linear
//!   interpolation of the wall, second order.
//!
//! Tolerances: link counts exact; C_L positive and within 0.01 of the reference.
//!
//! Skipped visibly (`OMP-SKIP` line) when no compute device is present; `OMP_REQUIRE_LBM=1` turns the skip into a
//! failure. Run: about 10 s in release mode.

mod common;

use common::*;
use std::f64::consts::PI;

struct Channel {
    nx: usize,
    ny: usize,
    cx: f64,
    cy: f64,
    r: f64,
    dx: f64,
}

fn channel(k: usize, s: f64) -> Channel {
    let (h, l, cx0, r) = (0.41, 2.2, 0.2, 0.05);
    let dx = h / k as f64;
    let nx = (l / dx).round() as usize;
    let ny = k + 2;
    let xmin = 0.5 * (l - 2.0 * cx0) - 0.5 * nx as f64 * dx;
    let ymin = -0.5 * ny as f64 * dx;
    Channel { nx, ny, cx: -xmin / dx, cy: (-0.005 + s * dx - ymin) / dx, r: r / dx, dx }
}

fn polygon(r: f64) -> Vec<f32> {
    (0..96)
        .flat_map(|i| {
            let a = 2.0 * PI * i as f64 / 96.0;
            [(r * a.cos()) as f32, (r * a.sin()) as f32]
        })
        .collect()
}

/// `IBB STATS` totals right after `START`.
fn links(k: usize, s: f64) -> (u64, u64) {
    let c = channel(k, s);
    let mut cli = Lbm::spawn();
    cli.send(&format!("INIT {} {} 1 0.01 0 0 0 0 0 -1 lattice=D2Q9 fp=FP32 thermal=0 ibb=1", c.nx, c.ny));
    cli.send("BOUNDARY y0 wall 0 0 0 1 1");
    cli.send("BOUNDARY y1 wall 0 0 0 1 1");
    cli.send_header_payload("OBJECT 0 poly 0", "POLY 96", &polygon(c.r));
    cli.send(&format!("POSE 0 {:.9e} {:.9e} 5e-1 1 0 0 0 0 0 0 0 0 0", c.cx, c.cy));
    cli.send("START");
    let (total, _) = ibb_stats(&cli.send("IBB STATS"));
    cli.quit();
    total
}

/// `(C_D, C_L)` at 30 s.
fn coefficients(k: usize) -> (f64, f64) {
    let c = channel(k, 0.0);
    let (nu, u_mean) = (1e-3, 0.2);
    let um = 0.03 / 1.5;
    let dt = um * c.dx / u_mean;
    let nu_lat = nu * dt / (c.dx * c.dx);
    let mut cli = Lbm::spawn();
    cli.send(&format!("INIT {} {} 1 {nu_lat:e} 0 0 0 0 0 -1 lattice=D2Q9 fp=FP32 thermal=0 ibb=1", c.nx, c.ny));
    cli.send(&format!("BOUNDARY x0 parabolic {um:e} 0 0 1 1"));
    cli.send("BOUNDARY x1 outlet 0 0 0 1 1");
    cli.send("BOUNDARY y0 wall 0 0 0 1 1");
    cli.send("BOUNDARY y1 wall 0 0 0 1 1");
    cli.send(&format!("INITFLOW {um:e} 0 0 1"));
    cli.send(&format!("STARTUP ramp={}", (3.0 / dt).round() as u64));
    cli.send_header_payload("OBJECT 0 poly 0", "POLY 96", &polygon(c.r));
    cli.send(&format!("POSE 0 {:.9e} {:.9e} 5e-1 1 0 0 0 0 0 0 0 0 0", c.cx, c.cy));
    cli.send("START");
    let steps = (30.0 / dt).round() as u64;
    let chunk = (steps / 60).max(1);
    let mut done = 0;
    let mut reply = Vec::new();
    while done < steps {
        let n = chunk.min(steps - done);
        reply = cli.send(&format!("STEP {n} 1 0"));
        done += n;
    }
    cli.quit();
    let f = force(&reply, 0);
    let q = 0.5 * um * um * 2.0 * c.r;
    (f[0] / q, f[1] / q)
}

#[test]
fn ibb_links_of_misvoxelized_nodes() {
    if !require_device("ibb_links_of_misvoxelized_nodes") {
        return;
    }
    assert_eq!(links(61, -0.45), (144, 0), "K = 61, s = -0.45: every link has a wall distance");
    for (k, n) in [(46, 110), (123, 288), (150, 354)] {
        assert_eq!(links(k, -0.45), (n, 0), "K = {k}, s = -0.45");
    }
}

#[test]
fn ibb_lift_without_halfway_links() {
    if !require_device("ibb_lift_without_halfway_links") {
        return;
    }
    for k in [149, 130] {
        let (cd, cl) = coefficients(k);
        eprintln!("Schaefer-Turek 2D-1, K = {k}: C_D {cd:.4}, C_L {cl:.5}");
        assert!(cl > 0.0 && (cl - 0.010619).abs() < 0.01, "K = {k}: C_L {cl:.5} (reference 0.010619)");
        assert!((cd / 5.5795 - 1.0).abs() < 0.02, "K = {k}: C_D {cd:.4} (reference 5.5795)");
    }
}
