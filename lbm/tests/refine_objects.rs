//! Objects on a refinement level: the bodies inside a `LEVEL` box are simulated on the level (geometry scaled by
//! two, curved-wall links and momentum exchange on the level), and their forces are mapped back to the lattice.
//!
//! Cases and measured values (protocol client, D2Q9, FP32, curved walls):
//! * Schaefer-Turek 2D-1 (Re = 20, channel 4.1 D x 22 D, cylinder at (2 D, 2 D) above the lower wall, parabolic
//!   inflow of mean lattice velocity 0.02, peak 0.03, raised with `FARFIELD` over four acoustic transits of the
//!   channel length by a quintic smooth step, then three flow-through times): reference C_D = 5.5795,
//!   C_L = 0.010619 (Schaefer & Turek, *Notes Numer. Fluid Mech.* 52, 1996). Uniform lattice D = 10: C_D = 5.7028
//!   (+2.21 %), C_L = 0.01494; with a level over [6, 65) x [4, 39) around the cylinder and its near wake (D = 20 on
//!   the level): C_D = 5.5956 (+0.29 %), C_L = 0.01254; uniform lattice D = 20: C_D = 5.6206 (+0.74 %),
//!   C_L = 0.01193. After ten
//!   flow-through times the values settle at +2.17 %, +0.25 % and +0.59 %; the residual of the fine lattice is the
//!   compressibility error of the lattice Mach number (about +0.5 % at a peak of 0.03).
//! * Inclined channel (walls at atan(1/2) to the lattice, body-force Poiseuille flow, tau = 0.8) with a level
//!   spanning the whole periodic box, probes at the level's cell centres: relative L2 error 1.161e-2, 2.898e-3,
//!   6.920e-4 at M = 10, 20, 40 (orders 2.00, 2.07), as a uniform lattice of twice the size at the level's
//!   relaxation time (tau = 1.1: 1.020e-2, 2.674e-3, 7.026e-4). Staircase walls: first order.
//!
//! Tolerances: level C_D within 0.6 % of the reference and its distance to the fine lattice below 0.4 of the coarse
//! lattice's (measured 0.20); C_L of the level closer to the fine lattice than the coarse one; inclined channel
//! orders 2 +/- 0.25 and the finest error below 9e-4.
//!
//! Skipped visibly (`OMP-SKIP` line) when no compute device is present; `OMP_REQUIRE_LBM=1` turns the skip into a
//! failure. Run: about 30 s in release mode.

mod common;

use common::*;
use std::f64::consts::PI;

/// `(C_D, C_L)` of the Schaefer-Turek 2D-1 cylinder of `d` cells, optionally with a level `[x0, x1) x [y0, y1)`.
fn schaefer_turek(d: usize, level: Option<[usize; 4]>) -> (f64, f64) {
    const UMAX: f64 = 0.03;
    let (h, l) = ((4.1 * d as f64).round() as usize, 22 * d);
    let (nx, ny) = (l, h + 2);
    let um = 2.0 * UMAX / 3.0;
    let nu = um * d as f64 / 20.0;
    let mut cli = Lbm::spawn();
    cli.send(&format!("INIT {nx} {ny} 1 {nu:.8e} 0 0 0 0 0 -1 lattice=D2Q9 fp=FP32 thermal=0 ibb=1"));
    cli.send("BOUNDARY x0 parabolic 0 0 0 1 1");
    cli.send("BOUNDARY x1 outlet 0 0 0 1 1");
    cli.send("BOUNDARY y0 wall 0 0 0 1 1");
    cli.send("BOUNDARY y1 wall 0 0 0 1 1");
    let c = (2 * d + 1) as f64;
    cli.send_header_payload("OBJECT 0 poly 0", "POLY 720", &circle_poly(d as f64 / 2.0, 720));
    cli.send(&format!("POSE 0 {c} {c} 0.5 1 0 0 0 0 0 0 0 0 0"));
    if let Some([x0, y0, x1, y1]) = level {
        cli.send(&format!("LEVEL {x0} {y0} 0 {x1} {y1} 1"));
    }
    cli.send("START");
    // parabolic inflow (mean velocity given) raised over four acoustic transits of the channel
    let ramp = (4.0 * nx as f64 * 3.0_f64.sqrt()) as u64;
    let chunk = (ramp / 50).max(1);
    let mut t = 0;
    while t < ramp {
        let s = ((t + chunk) as f64 / ramp as f64).min(1.0);
        let f = s * s * s * (10.0 - 15.0 * s + 6.0 * s * s);
        cli.send(&format!("FARFIELD {:.8e} 0 0", um * f));
        cli.send(&format!("STEP {chunk} {chunk} 0"));
        t += chunk;
    }
    let total = (3.0 * nx as f64 / um) as u64;
    let block = 2000;
    let mut reply = Vec::new();
    let mut done = 0;
    while done < total {
        reply = cli.send(&format!("STEP {block} {block} 0"));
        done += block;
    }
    if level.is_some() {
        let lv = cli.send("LEVEL STATS");
        assert!(lv[0].starts_with("LEVELS 1 "), "the level must be active: {lv:?}");
    }
    cli.quit();
    let f = force(&reply, 0);
    let q = 0.5 * um * um * d as f64;
    (f[0] / q, f[1] / q)
}

#[test]
fn refine_cylinder_st() {
    if !require_device("refine_cylinder_st") {
        return;
    }
    let d = 10;
    let coarse = schaefer_turek(d, None);
    let level = schaefer_turek(d, Some([6, 4, 65, 39]));
    let fine = schaefer_turek(2 * d, None);
    eprintln!("Schaefer-Turek 2D-1 (C_D, C_L): coarse {coarse:?}, level {level:?}, fine {fine:?}");
    let cd_ref = 5.5795;
    assert!((level.0 / cd_ref - 1.0).abs() < 0.006, "level C_D {:.4} against {cd_ref}", level.0);
    assert!(
        (level.0 - fine.0).abs() < 0.4 * (coarse.0 - fine.0).abs(),
        "level C_D {:.4} does not approach the fine lattice ({:.4}; coarse {:.4})",
        level.0,
        fine.0,
        coarse.0
    );
    assert!(
        (level.1 - fine.1).abs() < (coarse.1 - fine.1).abs(),
        "level C_L {:.5} not closer to the fine lattice ({:.5}) than the coarse one ({:.5})",
        level.1,
        fine.1,
        coarse.1
    );
}

/// Relative L2 error of the axial velocity in the inclined channel with a level over the whole box, sampled at the
/// level's cell centres.
fn inclined_channel(m: usize, ibb: bool) -> f64 {
    const TAU: f64 = 0.8;
    const Y0: f64 = 0.37;
    const UMAX: f64 = 0.01;
    let (nx, ny) = (2 * m, m);
    let s5 = 5.0_f64.sqrt();
    let h = m as f64 / s5;
    let nu = (TAU - 0.5) / 3.0;
    let g = 8.0 * nu * UMAX / (h * h);
    let (e, n) = ((2.0 / s5, 1.0 / s5), (-1.0 / s5, 2.0 / s5));
    let mut cli = Lbm::spawn();
    cli.send(&format!(
        "INIT {nx} {ny} 1 {nu:.9e} {:.9e} {:.9e} 0 0 0 -1 lattice=D2Q9 fp=FP32 thermal=0 ibb={}",
        g * e.0,
        g * e.1,
        u8::from(ibb)
    ));
    let (xa, xb) = (-4.0, nx as f64 + 4.0);
    let lo = |x: f64| Y0 + x / 2.0 + m as f64 / 2.0;
    let hi = |x: f64| Y0 + x / 2.0 + m as f64;
    let poly: Vec<f32> = [xa, lo(xa), xb, lo(xb), xb, hi(xb), xa, hi(xa)].iter().map(|&v| v as f32).collect();
    cli.send_header_payload("OBJECT 0 poly 0", "POLY 4", &poly);
    cli.send("POSE 0 0 0 0.5 1 0 0 0 0 0 0 0 0 0");
    cli.send(&format!("LEVEL 0 0 0 {nx} {ny} 1"));
    let (mut pts, mut dist) = (Vec::new(), Vec::new());
    for x in 0..2 * nx {
        for y in 0..2 * ny {
            let (px, py) = ((x as f64 + 0.5) / 2.0, (y as f64 + 0.5) / 2.0);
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
    assert!(cli.send("LEVEL STATS")[0].starts_with("LEVELS 1 "), "the level must be active");
    cli.quit();
    let (mut num, mut den) = (0.0, 0.0);
    for (i, d) in dist.iter().enumerate() {
        let p = probe(&reply, i);
        let up = p[1] * e.0 + p[2] * e.1;
        let ua = g / (2.0 * nu) * d * (h - d);
        num += (up - ua) * (up - ua);
        den += ua * ua;
    }
    (num / den).sqrt()
}

#[test]
fn refine_inclined_channel_walls_on_level() {
    if !require_device("refine_inclined_channel_walls_on_level") {
        return;
    }
    let e: Vec<f64> = [10, 20, 40].iter().map(|&m| inclined_channel(m, true)).collect();
    let orders = [(e[0] / e[1]).log2(), (e[1] / e[2]).log2()];
    eprintln!("inclined channel on a level: L2 {e:?}, orders {orders:?}");
    assert!(orders.iter().all(|o| (o - 2.0).abs() < 0.25), "orders {orders:?}");
    assert!(e[2] < 9e-4, "finest error {:.3e}", e[2]);
}

#[test]
fn refine_object_face_and_link_count() {
    if !require_device("refine_object_face_and_link_count") {
        return;
    }
    // cylinder of radius 6 at the centre of a 48 x 48 periodic box: 116 curved-wall links on the lattice
    let run = |level: Option<&str>| {
        let mut cli = Lbm::spawn();
        cli.send("INIT 48 48 1 0.05 0 0 0 0 0 -1 lattice=D2Q9 fp=FP32 thermal=0 ibb=1");
        cli.send_header_payload("OBJECT 0 poly 0", "POLY 360", &circle_poly(6.0, 360));
        cli.send("POSE 0 24 24 0.5 1 0 0 0 0 0 0 0 0 0");
        if let Some(l) = level {
            cli.send(l);
        }
        cli.send("START");
        cli.send("STEP 10 10 0");
        let on = cli.send("LEVEL STATS")[0].starts_with("LEVELS 1 ");
        let (total, _) = ibb_stats(&cli.send("IBB STATS"));
        cli.quit();
        (on, total.0)
    };
    let (_, coarse) = run(None);
    // a box that cuts the body, and one whose face is closer than three cells: the refinement is off
    for l in ["LEVEL 16 16 0 32 32 1", "LEVEL 20 14 0 36 34 1"] {
        let (on, links) = run(Some(l));
        assert!(!on, "`{l}` crosses or touches the body and must be off");
        assert_eq!(links, coarse, "links with the level off");
    }
    // a box with room around the body: the links are those of the level (about twice as many)
    let (on, fine) = run(Some("LEVEL 12 12 0 36 36 1"));
    assert!(on, "the level around the body must be active");
    let ratio = fine as f64 / coarse as f64;
    assert!((1.8..2.2).contains(&ratio), "fine / coarse links {fine} / {coarse}");
}
