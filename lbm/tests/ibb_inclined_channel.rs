//! Plane Poiseuille flow in a channel inclined to the lattice: grid convergence of halfway (staircase) and
//! interpolated (Bouzidi) bounce-back walls.
//!
//! Reference: the body-force driven flow between two parallel walls a distance h apart is
//! u(d) = g / (2 nu) * d (h - d) along the channel axis, d the distance from one wall. A channel at angle
//! atan(1/2) to the x axis cuts the lattice links at every wall distance q in (0, 1), so the staircase walls sit up
//! to half a cell away from the true wall (first-order error), while the linearly interpolated bounce-back of
//! Bouzidi, Firdaouss and Lallemand (Phys. Fluids 13, 2001) places the wall at the true distance along each link
//! and is second order in space (Ginzburg and d'Humieres, Phys. Rev. E 68, 066614, 2003, for the discrete
//! analysis of the interpolated schemes in Poiseuille flow).
//!
//! Setup: fully periodic box 2M x M (D2Q9, BGK, FP32, tau = 0.8). One solid object, a parallelogram band between
//! the lines y = y0 + x/2 + M/2 and y = y0 + x/2 + M (y0 = 0.37, longer than the box so that the periodic images
//! close it), leaves a fluid band of normal width h = M / sqrt(5) and repeats with the box. The volume force
//! g (cos a, sin a) drives a centerline velocity of 0.01. The run lasts 12 diffusion times h^2 / (pi^2 nu), after
//! which the slowest transient has decayed by exp(-12) = 6e-6, below the smallest measured error. Every fluid cell
//! is a probe; the error norm is the relative L2 norm of the axial velocity against the exact profile at the cell
//! centers.
//!
//! Measured (M = 20, 40, 80): interpolated walls L2 = 8.69e-3, 2.22e-3, 5.74e-4 (observed orders 1.97, 1.95);
//! staircase walls L2 = 7.04e-2, 3.49e-2, 1.74e-2 (orders 1.01, 1.01). The curved-wall link count is 14 M with no
//! fallback links (every fluid cell next to a wall has a fluid neighbor on the far side). Both errors are
//! dominated by a flux deficit (the mean axial velocity is 8.7e-3, 2.3e-3, 5.9e-4 below the exact mean with
//! interpolated walls).
//!
//! Mass: the interpolated bounce-back does not conserve mass by itself; here it loses about 2.8e-5 per step at
//! M = 80 (6.9e-5 of the fluid mass over the run). The helper puts the lost mass back at the wall nodes, so the
//! mean density of the fluid cells stays within 1e-7 of 1 (measured 4.5e-9, 7.3e-9, 9.1e-8 with interpolated
//! walls; 5e-10, -2.9e-8, -6.6e-8 with staircase walls, FP32 noise of the probe average). Without the correction
//! the density falls by 6.9e-5 at M = 80, the dynamic viscosity rho nu falls with it, and the faster flow hides
//! part of the flux deficit (L2 5.01e-4 instead of 5.74e-4): a lucky cancellation, not accuracy.
//!
//! Tolerances: orders 2 +/- 0.25 and 1 +/- 0.2 (the measured orders are within 0.05 of the design orders); the
//! finest interpolated error below 7e-4 (measured 5.74e-4) and at least 10 times below the staircase error
//! (measured ratio 30); the mean density within 1e-6 of 1 for both wall types (the leak without the correction is
//! 68 times larger at M = 80).
//!
//! Skipped visibly (`OMP-SKIP` line) when no compute device is present; `OMP_REQUIRE_LBM=1` turns the skip into a
//! failure. Run: about 2 s in release mode.

mod common;

use common::*;
use std::f64::consts::PI;

const TAU: f64 = 0.8;
const Y0: f64 = 0.37;
const UMAX: f64 = 0.01;

/// Relative L2 error of the axial velocity, mean density - 1 of the fluid cells and the `IBB STATS` totals for an
/// inclined channel in a 2M x M box.
fn channel_error(m: usize, ibb: bool) -> (f64, f64, (u64, u64)) {
    let (nx, ny) = (2 * m, m);
    let s5 = 5.0_f64.sqrt();
    let h = m as f64 / s5;
    let nu = (TAU - 0.5) / 3.0;
    let g = 8.0 * nu * UMAX / (h * h);
    let e = (2.0 / s5, 1.0 / s5);
    let n = (-1.0 / s5, 2.0 / s5);

    let mut cli = Lbm::spawn();
    cli.send(&format!(
        "INIT {nx} {ny} 1 {nu:.9e} {:.9e} {:.9e} 0 0 0 -1 lattice=D2Q9 fp=FP32 thermal=0 ibb={}",
        g * e.0,
        g * e.1,
        u8::from(ibb)
    ));
    for f in ["x0", "x1", "y0", "y1"] {
        cli.send(&format!("BOUNDARY {f} periodic 0 0 0 1 1"));
    }
    let (xa, xb) = (-4.0, nx as f64 + 4.0);
    let lo = |x: f64| Y0 + x / 2.0 + m as f64 / 2.0;
    let hi = |x: f64| Y0 + x / 2.0 + m as f64;
    let poly: Vec<f32> =
        [xa, lo(xa), xb, lo(xb), xb, hi(xb), xa, hi(xa)].iter().map(|&v| v as f32).collect();
    cli.send_header_payload("OBJECT 0 poly 0", "POLY 4", &poly);
    cli.send("POSE 0 0 0 0.5 1 0 0 0 0 0 0 0 0 0");

    let mut pts = Vec::new();
    let mut dist = Vec::new();
    for x in 0..nx {
        for y in 0..ny {
            let (px, py) = (x as f64 + 0.5, y as f64 + 0.5);
            let d = (n.0 * px + n.1 * (py - Y0)).rem_euclid(2.0 * h);
            if d > 0.0 && d < h {
                pts.extend_from_slice(&[px as f32, py as f32, 0.5]);
                dist.push(d);
            }
        }
    }
    cli.send_payload(&format!("PROBES {}", dist.len()), &pts);
    cli.send("START");
    let steps = (12.0 * h * h / (PI * PI * nu)) as u64;
    let reply = cli.send(&format!("STEP {steps} 1 0"));
    let (total, _) = ibb_stats(&cli.send("IBB STATS"));
    cli.quit();

    let (mut num, mut den, mut drho) = (0.0, 0.0, 0.0);
    for (i, d) in dist.iter().enumerate() {
        let p = probe(&reply, i);
        drho += p[0] - 1.0;
        let up = p[1] * e.0 + p[2] * e.1;
        let ua = g / (2.0 * nu) * d * (h - d);
        num += (up - ua) * (up - ua);
        den += ua * ua;
    }
    ((num / den).sqrt(), drho / dist.len() as f64, total)
}

#[test]
fn ibb_inclined_channel_converges_at_second_order() {
    if !require_device("ibb_inclined_channel_converges_at_second_order") {
        return;
    }
    let ms = [20_usize, 40, 80];
    let mut err_ibb = Vec::new();
    let mut err_stair = Vec::new();
    for &m in &ms {
        let (e1, r1, (links, fallbacks)) = channel_error(m, true);
        assert_eq!(links, 14 * m as u64, "M = {m}: curved-wall links");
        assert_eq!(fallbacks, 0, "M = {m}: fallback links in a channel many cells wide");
        let (e0, r0, (links0, _)) = channel_error(m, false);
        assert_eq!(links0, 0, "M = {m}: curved-wall links reported with ibb=0");
        assert!(r1.abs() < 1e-6, "M = {m}: mean density - 1 = {r1:.3e} with interpolated walls (mass not conserved)");
        assert!(r0.abs() < 1e-6, "M = {m}: mean density - 1 = {r0:.3e} with staircase walls");
        err_ibb.push(e1);
        err_stair.push(e0);
    }
    for k in 1..ms.len() {
        let r = (ms[k] / ms[k - 1]) as f64;
        let o1 = (err_ibb[k - 1] / err_ibb[k]).ln() / r.ln();
        let o0 = (err_stair[k - 1] / err_stair[k]).ln() / r.ln();
        assert!(
            (o1 - 2.0).abs() < 0.25,
            "interpolated walls: order {o1:.3} between M = {} and {} (errors {:.3e}, {:.3e})",
            ms[k - 1],
            ms[k],
            err_ibb[k - 1],
            err_ibb[k]
        );
        assert!(
            (o0 - 1.0).abs() < 0.2,
            "staircase walls: order {o0:.3} between M = {} and {} (errors {:.3e}, {:.3e})",
            ms[k - 1],
            ms[k],
            err_stair[k - 1],
            err_stair[k]
        );
    }
    let last = ms.len() - 1;
    assert!(err_ibb[last] < 7e-4, "interpolated walls: L2 error {:.3e} at M = 80", err_ibb[last]);
    assert!(
        err_stair[last] > 10.0 * err_ibb[last],
        "staircase error {:.3e} is not well above the interpolated error {:.3e} at M = 80",
        err_stair[last],
        err_ibb[last]
    );
}
