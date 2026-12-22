//! Darcy friction factor of the pipe model against the Colebrook-White equation and the laminar law.
//!
//! Colebrook-White: 1/sqrt(f) = -2 log10(rr/3.7 + 2.51/(Re sqrt(f))), solved here by an independent fixed-point
//! iteration. Moody chart values: smooth pipe at Re = 1e5 gives f = 0.0180, rr = 0.001 at Re = 1e5 gives f = 0.0222.
//! Laminar flow: f = 64/Re. Haaland and Churchill agree with Colebrook within 1 % at every point of the grid below
//! (hand evaluation of the published formulas: worst case 0.94 % for Haaland at Re = 1e5, smooth; 0.76 % for
//! Churchill at Re = 1e5, rr = 1e-3).

use omp::hyd::friction::{Corr, darcy};

fn colebrook_reference(re: f64, rr: f64) -> f64 {
    let mut inv = 7.0;
    for _ in 0..200 {
        inv = -2.0 * (rr / 3.7 + 2.51 * inv / re).log10();
    }
    1.0 / (inv * inv)
}

#[test]
fn friction_colebrook() {
    for &(re, rr) in &[(1e4_f64, 0.0_f64), (1e5, 0.0), (1e5, 1e-3), (1e6, 1e-4), (5e5, 5e-3), (2e7, 1e-5)] {
        let f = darcy(Corr::Colebrook, re, rr);
        let r = colebrook_reference(re, rr.max(1e-12));
        assert!((f - r).abs() / r < 1e-6, "Re {re} rr {rr}: {f} vs {r}");
        let h = darcy(Corr::Haaland, re, rr);
        assert!((h - r).abs() / r < 0.01, "Haaland Re {re} rr {rr}: {h} vs {r}");
        let c = darcy(Corr::Churchill, re, rr);
        assert!((c - r).abs() / r < 0.01, "Churchill Re {re} rr {rr}: {c} vs {r}");
    }
    let smooth = darcy(Corr::Colebrook, 1e5, 1e-9);
    assert!((smooth - 0.0180).abs() < 0.0003, "smooth pipe at Re 1e5: {smooth}");
    let rough = darcy(Corr::Colebrook, 1e5, 1e-3);
    assert!((rough - 0.0222).abs() < 0.0004, "rr 0.001 at Re 1e5: {rough}");
    for &re in &[50.0, 500.0, 2000.0] {
        let exact = 64.0 / re;
        for corr in [Corr::Colebrook, Corr::Haaland] {
            let f = darcy(corr, re, 1e-3);
            assert!((f - exact).abs() / exact < 1e-12, "laminar {corr:?} Re {re}: {f} vs {exact}");
        }
        let f_ch = darcy(Corr::Churchill, re, 1e-3);
        let tol = if re <= 500.0 { 1e-12 } else { 2e-3 };
        assert!((f_ch - exact).abs() / exact < tol, "laminar Churchill Re {re}: {f_ch} vs {exact}");
    }
}
