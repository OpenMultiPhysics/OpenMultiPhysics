//! Square-section cantilever (`Elastic block`, 1.0 × 0.1 × 0.1 m, E = 2 GPa, ν = 0.3, ρ = 1000 kg/m³):
//! symmetry preserves degenerate bending mode pairs (f₀ = f₁, f₂ = f₃), and refining the Hexa 8 mesh
//! from 20×2×2 (h = 0.05 m) to 40×4×4 (h = 0.025 m) converges monotonically to within 3 % of the
//! exact Timoshenko cantilever first bending frequency (Huang 1961, κ = 10(1+ν)/(12+11ν):
//! f_timo = 22.668 Hz; Euler–Bernoulli: f_eb = 22.845 Hz).

use crate::common::*;

#[test]
fn elastic_block_keeps_degenerate_bending_pairs() {
    let (l, w, e, nu, rho) = (1.0f64, 0.1f64, 2e9f64, 0.3f64, 1000.0f64);
    let i_ = w.powi(4) / 12.0;
    let a = w * w;
    let g = e / (2.0 * (1.0 + nu));
    let kappa = 10.0 * (1.0 + nu) / (12.0 + 11.0 * nu);
    let r2 = i_ / (a * l * l);
    let s2 = e * i_ / (kappa * g * a * l * l);
    // Solve Huang (1961) clamped-free Timoshenko frequency equation for the first eigenvalue b.
    let timo_det = |b: f64| -> f64 {
        let b2 = b * b;
        let disc = ((r2 - s2).powi(2) + 4.0 / b2).sqrt();
        let alpha = b * (0.5 * (-(r2 + s2) + disc)).sqrt();
        let beta = b * (0.5 * ((r2 + s2) + disc)).sqrt();
        2.0 + (b2 * (r2 - s2).powi(2) + 2.0) * alpha.cosh() * beta.cos()
            - b * (r2 + s2) / (1.0 - b2 * r2 * s2).sqrt() * alpha.sinh() * beta.sin()
    };
    let (mut lo, mut hi) = (3.0f64, 4.0f64);
    for _ in 0..100 {
        let m = 0.5 * (lo + hi);
        if timo_det(m) > 0.0 { lo = m } else { hi = m }
    }
    let f_timo = 0.5 * (lo + hi) / (2.0 * std::f64::consts::PI * l * l) * (e * i_ / (rho * a)).sqrt();

    // Default coarse demo (20×2×2 Hex8): degenerate bending pairs, mildly stiffened by linear-hex shear locking.
    let p_coarse = demo("Elastic block");
    let r_coarse = run(&p_coarse, 0);
    assert!(r_coarse.modes.len() >= 4);
    assert_rel_below(
        r_coarse.modes[0].freq,
        r_coarse.modes[1].freq,
        1e-6,
        "coarse mesh: degenerate bending pair 1 vs 2",
    );
    assert_rel_below(
        r_coarse.modes[2].freq,
        r_coarse.modes[3].freq,
        1e-6,
        "coarse mesh: degenerate bending pair 3 vs 4",
    );
    let f_coarse = r_coarse.modes[0].freq;
    assert!(
        f_coarse > f_timo && f_coarse < 1.09 * f_timo,
        "coarse Hex8 f1 = {f_coarse:.4} Hz vs Timoshenko {f_timo:.4} Hz"
    );

    // Refined mesh (40×4×4 Hex8, h = 0.025 m): keeps degenerate pairs and agrees with Timoshenko within ±3 %.
    let mut p_fine = p_coarse;
    for g_asset in &mut p_fine.geometries {
        if let Some(spec) = g_asset.mesh_spec.as_mut() {
            spec.size = 0.025;
            spec.min_size = 0.025;
        }
    }
    let r_fine = run(&p_fine, 0);
    assert!(r_fine.modes.len() >= 4);
    assert_rel_below(r_fine.modes[0].freq, r_fine.modes[1].freq, 1e-6, "fine mesh: degenerate bending pair 1 vs 2");
    assert_rel_below(r_fine.modes[2].freq, r_fine.modes[3].freq, 1e-6, "fine mesh: degenerate bending pair 3 vs 4");
    let f_fine = r_fine.modes[0].freq;
    assert!(f_fine < f_coarse, "refinement must reduce locking: {f_fine:.4} Hz vs {f_coarse:.4} Hz");
    assert_rel_below(f_fine, f_timo, 0.03, "refined Hex8 f1 vs Timoshenko");
}
