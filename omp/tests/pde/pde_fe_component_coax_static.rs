//! End-to-end run of the `pde_coax_electrostatics` example (PDE Field 2D, Electrostatics, Static):
//! coax with r_i = 0.45 mm at 1 V, r_o = 1.47 mm at 0 V, ε_r = 2.25, P2 on the curved annulus.
//!
//! Expected (Jackson 1999, §1.13): V(0.9 mm) = ln(r_o/r)/ln(r_o/r_i) = 0.414458 V,
//! C' = 2π ε₀ ε_r / ln(r_o/r_i) = 105.741 pF/m, electrode charges ±C'·1 V per metre.
//! Tolerances: probe value 1e-5 V (P2 error ~1e-6 at h = 0.05 mm), charges and capacitance 1e-4
//! relative (prototype: 4e-6 already at h ≈ 0.1 mm), relative balance error below 1e-9.

use crate::common::assert_abs_below;
use crate::common::run_case;
use std::sync::atomic::AtomicBool;

#[test]
fn pde_fe_component_coax_static() {
    let d = omp::demos::demos()
        .into_iter()
        .find(|d| d.id == "pde_coax_electrostatics")
        .expect("example pde_coax_electrostatics");
    let p = (d.build)();
    let r = run_case(&p, 0, &AtomicBool::new(false), &mut |_| {});
    assert!(r.error.is_none(), "{:?}\n{}", r.error, r.log.join("\n"));
    let metric = |pre: &str| {
        r.metrics
            .iter()
            .find(|m| m.0 == "Coax" && m.1.starts_with(pre))
            .map(|m| m.2)
            .unwrap_or_else(|| panic!("metric {pre}"))
    };
    let (ri, ro, er, e0): (f64, f64, f64, f64) = (0.45e-3, 1.47e-3, 2.25, 8.8541878128e-12);
    let c_exact = 2.0 * std::f64::consts::PI * e0 * er / (ro / ri).ln();
    let v_exact = (ro / 0.9e-3).ln() / (ro / ri).ln();
    let v = metric("V probe");
    let qi = metric("charge inner");
    let qo = metric("charge outer");
    let c = metric("capacitance");
    println!("V {v:.7} (exact {v_exact:.7}), Q {qi:.6e} / {qo:.6e}, C {c:.6e} (exact {c_exact:.6e})");
    assert_abs_below(v, v_exact, 1e-5, "v vs v_exact");
    assert!(((qi - c_exact) / c_exact).abs() < 1e-4);
    assert!(((qo + c_exact) / c_exact).abs() < 1e-4);
    assert!(((c - c_exact) / c_exact).abs() < 1e-4);
    assert!(metric("balance error") < 1e-9);
    // When run as a companion alongside the dielectric FE solid + circuit static solve, Chrono emits two static frames
    // (0: initial, 1: equilibrium); otherwise the standalone PDE solver emits one.
    assert!(r.time.len() == 1 || r.time.len() == 2, "expected 1 or 2 static samples, got {}", r.time.len());
}
