//! Induction hardening & spray quench: Curie skin-depth jump $\delta_{\text{hot}}/\delta_{\text{cold}}$
//! and Koistinen–Marburger (1959) martensite transformation $f_M = 1 - \exp(-\beta(M_s - T))$.

use omp::am::{
    CurieMaterial, InductionQuenchConfig, InductionQuenchSolver, koistinen_marburger, skin_depth,
};

#[test]
fn curie_skin_depth_jump_and_koistinen_marburger() {
    let mat = CurieMaterial::steel_1045();
    let cfg = InductionQuenchConfig {
        radius: 0.020,
        length: 0.100,
        nr: 50,
        nz: 1,
        freq_hz: 25_000.0,
        h_surface: 1.8e5,
        t_heat: 3.0,
        t_quench: 6.0,
        dt: 0.01,
        ..Default::default()
    };

    // Analytic skin-depth jump across Curie temperature: mu_r drops from mu_r0=85 to ~1
    let d_cold = skin_depth(cfg.freq_hz, mat.mu_r(293.15, 0.0), mat.sigma(293.15));
    let d_hot = skin_depth(cfg.freq_hz, mat.mu_r(1250.0, 0.0), mat.sigma(1250.0));
    let ratio = d_hot / d_cold;
    let expected_ratio = ((mat.mu_r(293.15, 0.0) * mat.sigma(293.15))
        / (mat.mu_r(1250.0, 0.0) * mat.sigma(1250.0)))
    .sqrt();
    assert!(
        (ratio - expected_ratio).abs() / expected_ratio < 1e-6,
        "Curie skin-depth jump ratio {ratio:.4} vs analytic {expected_ratio:.4}"
    );
    assert!(ratio > 12.0, "expected >12x skin-depth expansion above Curie temp, got {ratio:.2}");

    let res = InductionQuenchSolver::new(mat.clone(), cfg).solve().expect("induction solve");
    assert!(
        res.delta_hot_m / res.delta_cold_m > 10.0,
        "simulated surface skin depth jumped from {:.3} mm to {:.3} mm",
        res.delta_cold_m * 1e3,
        res.delta_hot_m * 1e3
    );

    // Surface cell reaches full austenitization (> Ac3) and transforms per Koistinen-Marburger
    let nr = res.r_centers.len();
    let t_surf_end = res.temp_k[nr - 1];
    let fm_surf = res.f_martensite[nr - 1];
    let km_exact = koistinen_marburger(t_surf_end, mat.ms, mat.km_beta);
    assert!(
        (fm_surf - km_exact).abs() < 1e-3,
        "surface martensite fraction {fm_surf:.4} vs Koistinen-Marburger {km_exact:.4} at T={t_surf_end:.2} K"
    );
    assert!(res.case_depth_m > 5e-4, "expected positive hardened case depth, got {} m", res.case_depth_m);

    // Global energy conservation check: E_induced - E_lost == E_stored within 1% (from linearized radiation Picard)
    let e_bal = (res.energy_induced_j - res.energy_lost_j - res.energy_stored_j).abs()
        / res.energy_induced_j.max(1.0);
    assert!(
        e_bal < 0.01,
        "energy balance residual {e_bal:.4e} (induced={}, lost={}, stored={})",
        res.energy_induced_j,
        res.energy_lost_j,
        res.energy_stored_j
    );
}
