//! Static tetrahedral cantilever deflection against Timoshenko beam theory,
//! δ = F·L³/(3·E·I) + F·L/(κ·G·A) (κ = 5/6).
//!
//! Verifies both that the default linear `Tetra 4` demo exhibits shear locking (stiffer than beam
//! theory) and that switching to quadratic `Tetra 10` eliminates the locking and agrees with beam
//! theory within 5 %.

use crate::common::*;

#[test]
fn static_tet_beam_deflection() {
    let (l, w, e, nu, f_tip) = (1.0f64, 0.1f64, 2.1e11f64, 0.3f64, 1e4f64);
    let ei = e * w.powi(4) / 12.0;
    let g = e / (2.0 * (1.0 + nu));
    let exact = -(f_tip * l.powi(3) / (3.0 * ei) + f_tip * l / ((5.0 / 6.0) * g * w * w));

    // Default demo: linear Tetra 4 (shear-locked, stiffer than beam theory).
    let p_t4 = demo("Tetrahedral beam");
    let r_t4 = run(&p_t4, 0);
    let d_t4 = last(&r_t4, "Bar", "tip mean displacement z");
    assert!(d_t4 < 0.0 && d_t4.abs() < exact.abs(), "Tetra 4 expected shear-locked deflection: {d_t4} vs {exact}");

    // Quadratic Tetra 10 removes linear-tet shear locking and matches beam theory within 5 %.
    let mut p_t10 = p_t4;
    let bar = p_t10.components.iter_mut().find(|c| c.name == "Bar").expect("Bar");
    bar.params.insert("element".into(), ch("Tetra 10 (corotational)"));
    for g_asset in &mut p_t10.geometries {
        if let Some(spec) = g_asset.mesh_spec.as_mut() {
            spec.shape = ElemShape::Tet10;
            spec.size = 0.04;
            spec.min_size = 0.04;
        }
    }
    let r_t10 = run(&p_t10, 0);
    let d_t10 = last(&r_t10, "Bar", "tip mean displacement z");
    assert!(
        rel(d_t10, exact) < 0.05,
        "Tetra 10 tip deflection {d_t10:.6e} m vs Timoshenko {exact:.6e} m ({:.2} % off)",
        100.0 * rel(d_t10, exact)
    );
    assert!(
        (d_t10 - exact).abs() < (d_t4 - exact).abs(),
        "Tetra 10 ({d_t10:.6e}) should be closer to beam theory ({exact:.6e}) than Tetra 4 ({d_t4:.6e})"
    );
}
