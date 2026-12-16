//! Stress recovery of Craig-Bampton reduced parts (Chrono::Modal ChCmsAssembly with internal-node update): a
//! cantilever Euler beam (L = 1 m, 10 × 10 mm, E = 200 GPa) clamped at "end A" and loaded by P = 0.1 N at "end B",
//! reduced with 4 fixed-interface modes and the two end nodes as boundary nodes, against the unreduced part.
//!
//! The static constraint modes of the Craig-Bampton basis span the exact static response to loads on boundary
//! nodes, so the reduced part reproduces the full static solution, and the internal nodes recovered from the
//! modal coordinates give the full section forces. Expected: tip deflection P L³ / (3 E I) = 2.0e-4 m, root moment
//! |My| = P L = 0.1 N m and root bending stress σ = M c / I = 6 P L / w³ = 0.6 MPa. Tolerance 1 % between reduced and
//! full and against beam theory (the slender beam, 20 elements, is exact for Euler elements at the nodes).

use crate::common::*;

#[test]
fn cms_stress_recovery_cantilever() {
    let (l, w, e, p) = (1.0f64, 0.01f64, 2e11f64, 0.1f64);
    let full = beam_cantilever("Euler beam", l, w, e, p, 0.05);
    let mut reduced = full.clone();
    for c in reduced.components.iter_mut().filter(|c| c.kind == "fe_line") {
        c.params.insert("reduce".into(), Value::Bool(true));
        c.params.insert("n_modes".into(), i(4));
        c.params.insert("reduction".into(), ch("Craig-Bampton"));
    }
    let (rf, rr) = (run(&full, 0), run(&reduced, 0));
    let i_ = w.powi(4) / 12.0;
    let tip = p * l.powi(3) / (3.0 * e * i_);
    let m_root = p * l;
    for (what, r) in [("full", &rf), ("reduced", &rr)] {
        let z = last(r, "Beam", "end B displacement z");
        assert!(rel(-z, tip) < 0.01, "{what}: tip deflection {} vs {tip}", -z);
        let my = last(r, "Beam", "section bending moment My (peak)").abs();
        assert!(rel(my, m_root) < 0.01, "{what}: root moment {my} vs {m_root}");
        let sigma = my * (0.5 * w) / i_;
        assert!(rel(sigma, 6.0 * p * l / w.powi(3)) < 0.01, "{what}: root stress {sigma}");
    }
    let (mf, mr) =
        (last(&rf, "Beam", "section bending moment My (peak)"), last(&rr, "Beam", "section bending moment My (peak)"));
    assert!(rel(mr, mf) < 0.01, "reduced {mr} vs full {mf} N m");
    let (vf, vr) =
        (last(&rf, "Beam", "section shear force Vz (peak)"), last(&rr, "Beam", "section shear force Vz (peak)"));
    assert!(rel(vr, vf) < 0.01, "shear: reduced {vr} vs full {vf} N");
}
