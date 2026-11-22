//! torsional modes match eigenvalues.

mod common;
use common::*;

#[test]
fn torsional_modes_match_eigenvalues() {
    let r = run(&demo("Torsional vibration"), 0);
    // det(K − ω²J) = 0 for J = diag(1.2, 0.4, 0.8), k = 5e4, 2e4, 1e4 (computed independently)
    let exact = [12.86481405, 31.9231094, 50.09404289];
    assert_eq!(r.modes.len(), 3);
    for (m, e) in r.modes.iter().zip(exact) {
        assert!((m.freq - e).abs() / e < 1e-6, "{} vs {e}", m.freq);
    }
}
