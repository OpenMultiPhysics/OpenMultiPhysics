//! WBM validation: far field matches exact.

mod common;
use common::*;

#[test]
fn far_field_matches_exact() {
    let m = examples::by_id("cyl_rigid").unwrap();
    let prep = Arc::new(m.prepare().unwrap());
    let sol = solver::solve(prep, &Settings::new(500.0, 2.5)).unwrap();
    for t in [0.0f64, 1.0, 2.0, 3.0] {
        let d = V3::xy(t.cos(), t.sin());
        let a = sol.far_field(d).unwrap();
        let b = analytic::far_field(m.analytic.as_ref().unwrap(), d, sol.k.re, sol.rho, sol.c.re, m.incident.as_ref())
            .unwrap();
        assert!((a - b).norm() < 1e-4 * b.norm().max(1e-3), "θ={t}: {a} vs {b}");
    }
}
