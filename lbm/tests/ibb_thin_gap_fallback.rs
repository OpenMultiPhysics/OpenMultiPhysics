//! Interpolated bounce-back in a gap one cell wide: the single-node branch, the halfway fallback and the per-object
//! switch against the exact steady state of the one-row lattice.
//!
//! The linear interpolated bounce-back of Bouzidi, Firdaouss and Lallemand (Phys. Fluids 13, 2001) reflects, for a
//! wall at distance q along the link from the fluid cell x_f,
//!
//!   q >= 1/2:  f_-i(x_f) = f*_i(x_f) / (2q) + (2q - 1) / (2q) * f*_-i(x_f)        (one fluid node)
//!   q <  1/2:  f_-i(x_f) = 2q f*_i(x_f) + (1 - 2q) f*_i(x_f - c_i)                (two fluid nodes)
//!
//! When x_f - c_i is not fluid (a gap narrower than two cells) the second form has no data, and the link falls back to
//! halfway bounce-back f_-i(x_f) = f*_i(x_f), the classical choice for under-resolved gaps.
//!
//! Reference: a periodic 4 x 4 box with a single fluid row between two flat objects, driven along x by the volume
//! force g. With wall distances A (below) and B (above) of the row center, the populations of the row obey a closed
//! linear recurrence (BGK with Guo forcing, D2Q9); its steady state has the closed form
//!
//!   u = g * [ 2 (tau - 1/2) + 6 A B / (A + B) - 3/2 ],
//!
//! where a fallback or halfway wall counts as distance 1/2 (A = B = 1/2 gives u = 2 g (tau - 1/2), the halfway
//! solution of He et al., J. Stat. Phys. 87, 1997, for one row). The formula matches a direct fixed-point solution of
//! the nine-population recurrence (iterated to a residual of 1e-16) to 1e-8 for tau = 0.8 and 1.1 and A, B between
//! 0.5 and 1; the wall term does not depend on tau.
//!
//! Cases at tau = 0.8, g = 1e-4 (the walls are rectangles: object 0 below the row, object 1 above):
//! * walls at y = 1.2 and 2.0: A = 0.3 (no second node, fallback), B = 0.5. Exact u/g = 0.6, the same as staircase
//!   walls. `IBB STATS` reports 24 links, 12 fallbacks (all 12 links of object 0: 3 per column, 4 columns).
//! * walls at y = 0.9 and 2.1: A = B = 0.6 (single-node branch, the cell beyond is solid but not needed). Exact
//!   u/g = 0.9; with `IBB OBJ 0 0` (object 0 staircase) A = 0.5, exact 0.736364.
//! * walls at y = 1.2 and 2.2: A = 0.3 (fallback), B = 0.7. Exact u/g = 0.85; with `IBB OBJ 1 0` 0.6.
//!
//! Measured: all cases within 3.2e-7 of the exact values (FP32 round-off), identical in the four columns, density
//! 1 within 1e-7. Tolerance 2e-6 relative: six times the largest measured deviation and far below the smallest
//! difference between the cases (0.05 g).
//!
//! Skipped visibly (`OMP-SKIP` line) when no compute device is present; `OMP_REQUIRE_LBM=1` turns the skip into a
//! failure. Run: about 2 s in release mode.

mod common;

use common::*;

const TAU: f64 = 0.8;
const G: f64 = 1e-4;

fn exact(a: f64, b: f64) -> f64 {
    2.0 * (TAU - 0.5) + 6.0 * a * b / (a + b) - 1.5
}

/// Steady `u / g` of the four row cells, the density of the first, and the `IBB STATS` counts.
fn slot(ylo: f32, yhi: f32, ibb: bool, off: Option<u32>) -> (Vec<f64>, f64, ((u64, u64), Vec<(u32, u64, u64)>)) {
    let nu = (TAU - 0.5) / 3.0;
    let mut cli = Lbm::spawn();
    cli.send(&format!("INIT 4 4 1 {nu:.9e} {G:e} 0 0 0 0 -1 lattice=D2Q9 fp=FP32 thermal=0 ibb={}", u8::from(ibb)));
    for f in ["x0", "x1", "y0", "y1"] {
        cli.send(&format!("BOUNDARY {f} periodic 0 0 0 1 1"));
    }
    cli.send_header_payload("OBJECT 0 poly 0", "POLY 4", &[-2.0, -0.4, 6.0, -0.4, 6.0, ylo, -2.0, ylo]);
    cli.send_header_payload("OBJECT 1 poly 0", "POLY 4", &[-2.0, yhi, 6.0, yhi, 6.0, 4.4, -2.0, 4.4]);
    for i in 0..2 {
        cli.send(&format!("POSE {i} 0 0 0.5 1 0 0 0 0 0 0 0 0 0"));
    }
    if let Some(id) = off {
        cli.send(&format!("IBB OBJ {id} 0"));
    }
    let pts: Vec<f32> = (0..4).flat_map(|x| [x as f32 + 0.5, 1.5, 0.5]).collect();
    cli.send_payload("PROBES 4", &pts);
    cli.send("START");
    let reply = cli.send("STEP 4000 1 0");
    let stats = ibb_stats(&cli.send("IBB STATS"));
    cli.quit();
    let u: Vec<f64> = (0..4).map(|i| probe(&reply, i)[1] / G).collect();
    (u, probe(&reply, 0)[0], stats)
}

fn check(label: &str, run: &(Vec<f64>, f64, ((u64, u64), Vec<(u32, u64, u64)>)), want: f64) {
    let (u, rho, _) = run;
    for (i, ui) in u.iter().enumerate() {
        assert!(
            (ui / want - 1.0).abs() < 2e-6,
            "{label}: u/g = {ui:.7} in column {i}, exact steady state of the one-row lattice {want:.7}"
        );
    }
    assert!((rho - 1.0).abs() < 1e-6, "{label}: density {rho:.8} (mass not conserved)");
}

#[test]
fn ibb_thin_gap_fallback_and_single_node_branch_match_exact_row_solution() {
    if !require_device("ibb_thin_gap_fallback_and_single_node_branch_match_exact_row_solution") {
        return;
    }
    // walls at 1.2 / 2.0: fallback below, q = 1/2 above; equals the staircase solution
    let stair = slot(1.2, 2.0, false, None);
    check("staircase, walls 1.2 / 2.0", &stair, exact(0.5, 0.5));
    let fb = slot(1.2, 2.0, true, None);
    check("interpolated, walls 1.2 / 2.0", &fb, exact(0.5, 0.5));
    assert_eq!(fb.2 .0, (24, 12), "walls 1.2 / 2.0: links and fallbacks");
    assert_eq!(fb.2 .1, vec![(0, 12, 12), (1, 12, 0)], "walls 1.2 / 2.0: per-object counts");
    let fb_off = slot(1.2, 2.0, true, Some(0));
    check("interpolated, object 0 off, walls 1.2 / 2.0", &fb_off, exact(0.5, 0.5));
    assert_eq!(fb_off.2 .1, vec![(1, 12, 0)], "IBB OBJ 0 0: only object 1 keeps curved-wall links");

    // walls at 0.9 / 2.1: q = 0.6 on both sides, single-node branch with a solid cell beyond the fluid row
    let wide = slot(0.9, 2.1, true, None);
    check("interpolated, walls 0.9 / 2.1", &wide, exact(0.6, 0.6));
    assert_eq!(wide.2 .0, (24, 0), "walls 0.9 / 2.1: links and fallbacks");
    let wide_off = slot(0.9, 2.1, true, Some(0));
    check("interpolated, object 0 off, walls 0.9 / 2.1", &wide_off, exact(0.5, 0.6));

    // walls at 1.2 / 2.2: fallback below, q = 0.7 above
    let mixed = slot(1.2, 2.2, true, None);
    check("interpolated, walls 1.2 / 2.2", &mixed, exact(0.5, 0.7));
    assert_eq!(mixed.2 .0, (24, 12), "walls 1.2 / 2.2: links and fallbacks");
    let mixed_off = slot(1.2, 2.2, true, Some(1));
    check("interpolated, object 1 off, walls 1.2 / 2.2", &mixed_off, exact(0.5, 0.5));
}
