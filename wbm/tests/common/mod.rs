//! Helpers shared by the WBM integration tests (one test per file in `tests/`).
#![allow(dead_code, unused_imports)]

pub use std::sync::Arc;
pub use wbm::geom::V3;
pub use wbm::solver::{self, Settings};
pub use wbm::{analytic, examples};

/// Minimum number of the 15 x 15 probe points at which both the solution and the analytic reference must exist:
/// points inside a scatterer, behind a baffle or outside a duct are skipped, but an error measured on a handful of
/// points (e.g. when evaluation fails almost everywhere) must not pass as agreement.
pub const MIN_COMPARED_POINTS: usize = 10;

/// Relative L2 error of the pressure of example `id` against its analytic solution on a 15 x 15 grid of probe points
/// over [-2, 2]^2 (2D) or the plane z = 0.3 (3D); at least [`MIN_COMPARED_POINTS`] points must be compared.
pub fn rel_error(id: &str, freq: f64, n: f64) -> f64 {
    let m = examples::by_id(id).unwrap();
    let prep = Arc::new(m.prepare().unwrap());
    let sol = solver::solve(prep.clone(), &Settings::new(freq, n)).unwrap();
    let an = m.analytic.as_ref().unwrap();
    let (mut num, mut den) = (0.0, 0.0);
    let mut compared = 0usize;
    for i in 0..15 {
        for j in 0..15 {
            let (x, y) = (-2.0 + 4.0 * i as f64 / 14.0, -2.0 + 4.0 * j as f64 / 14.0);
            let p = if m.is_3d() { V3::new(x, y, 0.3) } else { V3::xy(x, y) };
            let (Some(v), Some(ex)) =
                (sol.eval(p), analytic::pressure(an, p, sol.k.re, sol.rho, sol.c.re, m.incident.as_ref()))
            else {
                continue;
            };
            num += (v.p - ex).norm_sqr();
            den += ex.norm_sqr();
            compared += 1;
        }
    }
    eprintln!("OMP-MEASURE rel_error compared_points_{id} value={compared} ref=225 dev={:+.4e}", compared as f64 / 225.0 - 1.0);
    assert!(
        compared >= MIN_COMPARED_POINTS,
        "{id}: only {compared} of 225 probe points were compared (need >= {MIN_COMPARED_POINTS})"
    );
    (num / den).sqrt()
}
