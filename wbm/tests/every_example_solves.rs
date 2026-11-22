//! WBM validation: every example solves.

mod common;
use common::*;

#[test]
fn every_example_solves() {
    for e in examples::all() {
        let m = (e.build)();
        let prep = Arc::new(m.prepare().unwrap_or_else(|err| panic!("{}: {err}", e.id)));
        let sol = solver::solve(prep, &Settings::new(m.defaults.freq, m.defaults.n_trunc)).unwrap();
        assert!(sol.stats.residual < 1e-6, "{}: residual {}", e.id, sol.stats.residual);
    }
}

// ---- Bergen (2010) extensions
