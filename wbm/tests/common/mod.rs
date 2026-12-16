//! Helpers shared by the WBM integration tests (one test per file in `tests/`).
#![allow(dead_code, unused_imports)]

pub use std::sync::Arc;
pub use wbm::geom::V3;
pub use wbm::solver::{self, Settings};
pub use wbm::{analytic, examples};

pub fn rel_error(id: &str, freq: f64, n: f64) -> f64 {
    let m = examples::by_id(id).unwrap();
    let prep = Arc::new(m.prepare().unwrap());
    let sol = solver::solve(prep.clone(), &Settings::new(freq, n)).unwrap();
    let an = m.analytic.as_ref().unwrap();
    let (mut num, mut den) = (0.0, 0.0);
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
        }
    }
    (num / den).sqrt()
}
