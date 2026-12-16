//! Mirrors Chrono's btest_FEA_ANCFbeam_3243 / 3333_LargeDisplacement and btest_FEA_HHT (ANCF
//! cantilevers in the large-displacement regime): a cantilever under a dead tip load with
//! P·L²/EI = 2 is solved statically (nonlinear) and compared with the exact elastica.

use crate::common::*;

#[test]
fn beam_large_deflection_elastica() {
    let (l, w, e) = (1.0f64, 0.01f64, 2e11f64);
    let ei = e * w.powi(4) / 12.0;
    let alpha = 2.0;
    let p = alpha * ei / (l * l);
    let (d_ref, s_ref) = elastica_tip(alpha);
    for el in ["ANCF beam 3333", "ANCF beam 3243", "Euler beam", "IGA beam (Cosserat rod)"] {
        let (x, z) = beam_tip(&beam_cantilever(el, l, w, e, p, 0.05));
        assert!(
            (-z / l - d_ref).abs() < 0.01 && (-x / l - s_ref).abs() < 0.01,
            "{el}: δ/L {} (exact {d_ref}), Δ/L {} (exact {s_ref})",
            -z / l,
            -x / l
        );
    }
}
