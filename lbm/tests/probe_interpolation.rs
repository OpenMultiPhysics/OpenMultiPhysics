//! Interpolated flow probes: bilinear (2D) / trilinear (3D) weights about the cell centres with wall-aware
//! renormalization, against nearest-cell sampling (`PROBEMODE nearest`).
//!
//! Field: steady plane Poiseuille flow between halfway walls (y faces), periodic along x (and z), driven by a body
//! force so that the peak speed is U = 0.05 (tau = 0.8, channel width H = 16, 32, 64). The steady BGK solution is
//! exactly quadratic across the channel, so the parabola fitted through the cell-centre probes (least squares) is the
//! reference at any point. Probes sit a quarter cell off the cell centres along x, y (and z), over the middle 80 % of
//! the channel. Linear interpolation of a parabola u(y) = U (1 - (2 (y - y_c) / H)^2) a fraction s off a node errs
//! by U'' s (1 - s) / 2 = 4 U s (1 - s) / H^2 = 0.75 U / H^2 (second order); the nearest cell errs by |u'| s,
//! up to U / H (first order).
//!
//! Measured (max error / U, H = 16, 32, 64):
//! * D2Q9 linear: 2.930e-3, 7.354e-4, 1.893e-4 (orders 1.99, 1.96; theory 2.930e-3, 7.32e-4, 1.83e-4);
//! * D2Q9 nearest: 4.980e-2, 2.417e-2, 1.239e-2 (orders 1.04, 0.96);
//! * D3Q19 linear: 2.973e-3, 7.540e-4 (H = 16, 32); nearest 4.978e-2, 2.417e-2.
//!
//! Further checks on the H = 16 channel (8 cells along x):
//! * a probe at a cell centre returns the value of that cell exactly, in both modes;
//! * a probe between the wall row and the first fluid row (y = 1.2) leaves the solid cells out and returns the
//!   x-interpolation of the first fluid row (equal to its value here, the flow does not vary along x); a probe whose
//!   own cell is solid (y = 0.7) returns that cell's value, as nearest-cell sampling does; stencils wrap across the
//!   periodic x faces;
//! * two sub-domains split along y return the probes of one domain bit for bit (stencils across the split included):
//!   each sub-domain gathers the stencil cells it owns and the host applies the weights in one place for every path.
//!
//! Tolerances: linear error at most 1.1 x theory + 1e-5 U at each width and order >= 1.9 from H = 16 to 64; nearest
//! order 0.85 to 1.15; cell-centre and solid-cell probes equal between the modes to 1e-7 U; wall-aware values to
//! 1e-6 U; split-domain values equal.
//!
//! Skipped visibly (`OMP-SKIP` line) when no compute device is present; `OMP_REQUIRE_LBM=1` turns the skip into a
//! failure. Run: about 40 s in release mode.

mod common;

use common::*;

const U: f64 = 0.05;
const TAU: f64 = 0.8;

/// Steady plane Poiseuille flow of width `h` (walls on the y faces); returns the probe rows `(rho, ux, uy, uz)`.
fn channel(h: usize, nx: usize, three_d: bool, mode: &str, split: Option<&str>, pts: &[[f64; 3]]) -> Vec<[f64; 4]> {
    let nu = (TAU - 0.5) / 3.0;
    let g = 8.0 * nu * U / (h * h) as f64;
    let (ny, nz) = (h + 2, if three_d { 4 } else { 1 });
    let lattice = if three_d { "D3Q19" } else { "D2Q9" };
    let extra = split.map(|s| format!(" devices=0,0 split={s}")).unwrap_or_default();
    let mut cli = Lbm::spawn();
    cli.send(&format!("INIT {nx} {ny} {nz} {nu:.6e} {g:.6e} 0 0 0 0 -1 lattice={lattice} fp=FP32 thermal=0{extra}"));
    cli.send(&format!("PROBEMODE {mode}"));
    for f in ["x0", "x1"] {
        cli.send(&format!("BOUNDARY {f} periodic 0 0 0 1 1"));
    }
    for f in ["y0", "y1"] {
        cli.send(&format!("BOUNDARY {f} wall 0 0 0 1 1"));
    }
    if three_d {
        for f in ["z0", "z1"] {
            cli.send(&format!("BOUNDARY {f} periodic 0 0 0 1 1"));
        }
    }
    let flat: Vec<f32> = pts.iter().flat_map(|p| p.iter().map(|&v| v as f32)).collect();
    cli.send_payload(&format!("PROBES {}", pts.len()), &flat);
    cli.send("START");
    let steps = (4.0 * (h * h) as f64 / nu) as u64;
    let block = 1000_u64.max(steps / 4);
    let mut reply = Vec::new();
    let mut done = 0;
    while done < steps {
        reply = cli.send(&format!("STEP {block} {block} 0"));
        done += block;
    }
    cli.quit();
    (0..pts.len()).map(|i| probe(&reply, i)).collect()
}

/// Least-squares parabola `a y^2 + b y + c` through `(y, u)`.
fn fit_parabola(y: &[f64], u: &[f64]) -> [f64; 3] {
    let mut m = [[0.0_f64; 3]; 3];
    let mut r = [0.0_f64; 3];
    for (&yi, &ui) in y.iter().zip(u) {
        let row = [yi * yi, yi, 1.0];
        for a in 0..3 {
            for b in 0..3 {
                m[a][b] += row[a] * row[b];
            }
            r[a] += row[a] * ui;
        }
    }
    let det = |m: &[[f64; 3]; 3]| {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    };
    let d = det(&m);
    let mut out = [0.0; 3];
    for (k, o) in out.iter_mut().enumerate() {
        let mut mk = m;
        for a in 0..3 {
            mk[a][k] = r[a];
        }
        *o = det(&mk) / d;
    }
    out
}

/// Max error / U of the off-centre probes against the parabola through the cell-centre probes.
fn off_centre_error(h: usize, three_d: bool, mode: &str) -> f64 {
    let zc = if three_d { 2.5 } else { 0.5 };
    let ny = h + 2;
    let centres: Vec<[f64; 3]> = (1..ny - 1).map(|j| [1.5, j as f64 + 0.5, zc]).collect();
    let dz = if three_d { 0.25 } else { 0.0 };
    let off: Vec<[f64; 3]> = (1..ny - 2)
        .filter(|&j| (j as f64) > 0.1 * h as f64 && (j as f64) < 0.9 * h as f64)
        .map(|j| [1.75, j as f64 + 0.75, zc + dz])
        .collect();
    let pts: Vec<[f64; 3]> = centres.iter().chain(off.iter()).copied().collect();
    let rows = channel(h, 4, three_d, mode, None, &pts);
    let yc: Vec<f64> = centres.iter().map(|p| p[1]).collect();
    let uc: Vec<f64> = rows[..centres.len()].iter().map(|r| r[1]).collect();
    let [a, b, c] = fit_parabola(&yc, &uc);
    off.iter()
        .zip(&rows[centres.len()..])
        .map(|(p, r)| (r[1] - (a * p[1] * p[1] + b * p[1] + c)).abs() / U)
        .fold(0.0, f64::max)
}

#[test]
fn probe_linear_sampling_is_second_order_and_nearest_first_order() {
    if !require_device("probe_linear_sampling_is_second_order_and_nearest_first_order") {
        return;
    }
    for (three_d, widths) in [(false, vec![16_usize, 32, 64]), (true, vec![16, 32])] {
        let lin: Vec<f64> = widths.iter().map(|&h| off_centre_error(h, three_d, "linear")).collect();
        let near: Vec<f64> = widths.iter().map(|&h| off_centre_error(h, three_d, "nearest")).collect();
        for (&h, &e) in widths.iter().zip(&lin) {
            let theory = 0.75 / (h * h) as f64;
            assert!(e <= 1.1 * theory + 1e-5, "3D = {three_d}, H = {h}: linear error {e:.3e} U (theory {theory:.3e})");
        }
        let span = (widths[widths.len() - 1] / widths[0]) as f64;
        let order_lin = (lin[0] / lin[lin.len() - 1]).ln() / span.ln();
        let order_near = (near[0] / near[near.len() - 1]).ln() / span.ln();
        assert!(order_lin >= 1.9, "3D = {three_d}: linear order {order_lin:.2} ({lin:?})");
        assert!((0.85..=1.15).contains(&order_near), "3D = {three_d}: nearest order {order_near:.2} ({near:?})");
    }
}

#[test]
fn probe_cell_centre_wall_and_split_domain_cases() {
    if !require_device("probe_cell_centre_wall_and_split_domain_cases") {
        return;
    }
    let pts = [
        [1.5, 1.5, 0.5],  // centre of the first fluid row
        [5.5, 9.5, 0.5],  // centre in mid channel
        [1.8, 1.2, 0.5],  // between the wall row and the first fluid row
        [7.9, 1.2, 0.5],  // same, stencil across the periodic x faces
        [1.5, 0.7, 0.5],  // inside the wall row
        [3.3, 8.9, 0.5],  // stencils across the y split of the two-domain run
        [7.95, 9.1, 0.5], // across the split and the periodic faces
        [3.3, 9.6, 0.5],
    ];
    let lin = channel(16, 8, false, "linear", None, &pts);
    let near = channel(16, 8, false, "nearest", None, &pts);
    let split = channel(16, 8, false, "linear", Some("1,2,1"), &pts);
    for k in [0_usize, 1, 4] {
        for c in 0..4 {
            assert!(
                (lin[k][c] - near[k][c]).abs() <= 1e-7 * U,
                "probe {k} {:?}, component {c}: linear {} against nearest {}",
                pts[k],
                lin[k][c],
                near[k][c]
            );
        }
    }
    for k in [2_usize, 3] {
        assert!(
            (lin[k][1] - lin[0][1]).abs() <= 1e-6 * U,
            "probe {k} {:?}: {} against the first fluid row {} (solid cells must be left out)",
            pts[k],
            lin[k][1],
            lin[0][1]
        );
    }
    for (k, (a, b)) in lin.iter().zip(&split).enumerate() {
        assert_eq!(a, b, "probe {k} {:?}: single domain against two sub-domains", pts[k]);
    }
}
