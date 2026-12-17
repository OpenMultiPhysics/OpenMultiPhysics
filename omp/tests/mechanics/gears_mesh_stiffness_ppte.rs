//! Analytic checks for 3D involute spur/helical gear geometry, Weber–Banaschek slice-method
//! time-varying mesh stiffness, loaded STE / PPTE sensitivity to tip relief & crowning, and
//! face load distribution factor K_Hbeta under shaft misalignment.
//!
//! Independent references:
//! - F. L. Litvin & A. Fuentes, *Gear Geometry and Applied Theory*, 2nd ed., Cambridge Univ. Press,
//!   2004 (exact transverse contact ratio eps_alpha = 1.63519 for standard 20/40, 20 deg spur pair).
//! - C. Weber & K. Banaschek, *Formänderung und Profilrücknahme bei gerad- und schrägverzahnten
//!   Rädern*, Schriftenreihe Antriebstechnik Heft 11, 1953; P. Sainsot, P. Velex & O. Duverger,
//!   *ASME J. Mech. Des.* 126(4), 748–752, 2004; H. Ma et al., *Eng. Fail. Anal.* 44, 179–197, 2014
//!   (single-pair mesh stiffness c' ~ 11–14 N/(mm*um) at pitch point and cycle-mean c_gamma ~ 15–21
//!   N/(mm*um) for standard solid steel spur gears, E = 206 GPa, nu = 0.30).

use omp::gears::involute::{
    InvoluteGearPair, MicroGeometry, involute_flank_surface, involute_fn, involute_inv,
    single_pair_stiffness_per_width, solve_mesh_cycle,
};

#[test]
fn involute_geometry_mesh_stiffness_ppte_and_crowning() {
    // 1. Involute inverse round-trip check
    for deg in [14.5_f64, 20.0, 25.0, 30.0] {
        let a = deg.to_radians();
        let a_back = involute_inv(involute_fn(a));
        assert!((a_back - a).abs() < 1e-11, "inv^-1(inv({deg} deg)) mismatch");
    }

    // 2. Standard 20/40 spur gear (m = 3 mm, b = 30 mm, alpha = 20 deg, x = 0):
    //    Exact closed-form transverse contact ratio (Litvin & Fuentes 2004):
    //      r_b1 = 30*cos(20 deg) = 28.19078 mm, r_a1 = 33 mm
    //      r_b2 = 60*cos(20 deg) = 56.38156 mm, r_a2 = 63 mm
    //      p_bt = 3*pi*cos(20 deg) = 8.85639 mm
    //      eps_alpha = (sqrt(33^2 - r_b1^2) + sqrt(63^2 - r_b2^2) - 90*sin(20 deg)) / p_bt = 1.635186
    let spur = InvoluteGearPair::spur(20, 40, 3.0e-3, 30.0e-3);
    let g = spur.geometry().expect("valid spur geometry");
    assert!((g.a0_m - 0.090).abs() < 1e-9);
    assert!((g.aw_m - 0.090).abs() < 1e-9);
    assert!((g.eps_alpha - 1.635_186).abs() < 1e-5, "eps_alpha = {:.6} vs exact 1.635186", g.eps_alpha);
    assert!((g.eps_beta - 0.0).abs() < 1e-12);

    // Published Weber-Banaschek + Sainsot-Velex-Duverger (2004) / Ma et al. (2014) steel spur gear
    // single-tooth-pair mesh stiffness benchmark (E = 206 GPa, nu = 0.30, solid rim):
    //   - Pitch-point single-pair stiffness c'(xi_pitch) ~ 11-14 N/(mm*um) (analytical ref ~12.0 N/(mm*um), ±15%)
    //   - Tip/root entry and exit are strictly more compliant than pitch-point contact (cantilever arm effect)
    //   - Cycle-mean mesh stiffness c_gamma ~ c'*(0.75*eps_alpha + 0.25) ~ 15-21 N/(mm*um)
    let c_pitch = single_pair_stiffness_per_width(&spur, &g, 0.524);
    let c_entry = single_pair_stiffness_per_width(&spur, &g, 0.0);
    let c_exit = single_pair_stiffness_per_width(&spur, &g, 1.0);
    assert!(
        (c_pitch - 12.0e9).abs() / 12.0e9 < 0.15,
        "pitch-point single-pair c' = {:.3} N/(mm*um) vs published ~12.0 N/(mm*um) (±15%)",
        c_pitch * 1e-9
    );
    assert!(
        c_pitch > 1.3 * c_entry && c_pitch > 1.3 * c_exit,
        "pitch-point c' ({:.2}) must exceed tip/root entry ({:.2}) and exit ({:.2}) N/(mm*um)",
        c_pitch * 1e-9,
        c_entry * 1e-9,
        c_exit * 1e-9
    );

    let cycle_ideal = solve_mesh_cycle(&spur, 150.0, 64, 17).expect("solve ideal spur");
    // Analytical mean-to-single ratio for eps_alpha = 1.635: ~1.35-1.60 (63.5% double-pair, 36.5% single-pair)
    let expected_c_gamma_ref = c_pitch * (0.75 * g.eps_alpha + 0.25);
    assert!(
        (cycle_ideal.c_gamma_n_per_m2 - expected_c_gamma_ref).abs() / expected_c_gamma_ref < 0.20,
        "cycle mean c_gamma = {:.3} N/(mm*um) vs ISO-style c'*(0.75*eps_alpha+0.25) = {:.3} N/(mm*um)",
        cycle_ideal.c_gamma_n_per_m2 * 1e-9,
        expected_c_gamma_ref * 1e-9
    );
    assert!(
        cycle_ideal.c_gamma_n_per_m2 > 1.2e10 && cycle_ideal.c_gamma_n_per_m2 < 2.2e10,
        "unexpected c_gamma = {:.3e} N/m^2",
        cycle_ideal.c_gamma_n_per_m2
    );
    assert!(cycle_ideal.ppte_m > 1.0e-6, "unmodified spur should show double/single mesh PPTE");
    assert!((cycle_ideal.k_h_beta - 1.0).abs() < 0.05, "aligned spur K_Hbeta ~ 1.0, got {}", cycle_ideal.k_h_beta);

    // 3. Optimal tip relief matching single-pair deflection reduces PPTE vs unmodified spur
    let mut spur_relieved = spur.clone();
    spur_relieved.micro = MicroGeometry {
        tip_relief_pinion_m: 12.0e-6,
        tip_relief_wheel_m: 12.0e-6,
        tip_relief_length_frac: 0.28,
        tip_relief_exponent: 1.5,
        ..MicroGeometry::ideal()
    };
    let cycle_relieved = solve_mesh_cycle(&spur_relieved, 150.0, 64, 17).expect("solve relieved spur");
    assert!(
        cycle_relieved.ppte_m < cycle_ideal.ppte_m,
        "tip relief should reduce PPTE: relieved {:.2} um vs ideal {:.2} um",
        cycle_relieved.ppte_m * 1e6,
        cycle_ideal.ppte_m * 1e6
    );

    // 4. Shaft misalignment elevates K_Hbeta > 1.2; helix slope compensation restores K_Hbeta ~ 1.0
    let mut spur_mis = spur.clone();
    spur_mis.micro.misalignment_rad = 1.2e-3; // 36 um across 30 mm face width
    let cycle_mis = solve_mesh_cycle(&spur_mis, 150.0, 48, 25).expect("solve misaligned spur");
    assert!(cycle_mis.k_h_beta > 1.25, "misalignment should raise K_Hbeta > 1.25, got {}", cycle_mis.k_h_beta);
    let mut spur_comp = spur_mis.clone();
    spur_comp.micro.helix_slope_mod_m = spur_mis.face_width_m * spur_mis.micro.misalignment_rad;
    let cycle_comp = solve_mesh_cycle(&spur_comp, 150.0, 48, 25).expect("solve compensated spur");
    assert!(
        cycle_comp.k_h_beta < 1.05,
        "helix slope correction should restore K_Hbeta ~ 1.0, got {}",
        cycle_comp.k_h_beta
    );

    // 5. Helical gear (eps_beta >= 1.0) dramatically reduces PPTE compared to equivalent spur gear
    let helical = InvoluteGearPair::helical(20, 40, 3.0e-3, 22.0, 30.0e-3);
    let g_hel = helical.geometry().expect("valid helical");
    assert!(g_hel.eps_beta > 1.0, "expected overlap ratio > 1, got {}", g_hel.eps_beta);
    let cycle_hel = solve_mesh_cycle(&helical, 150.0, 64, 25).expect("solve helical");
    assert!(
        cycle_hel.ppte_m < 0.35 * cycle_ideal.ppte_m,
        "helical PPTE ({:.2} um) should be far lower than spur PPTE ({:.2} um)",
        cycle_hel.ppte_m * 1e6,
        cycle_ideal.ppte_m * 1e6
    );

    // 6. 3D flank surface mesh generation
    let mesh = involute_flank_surface(&helical, true, 12, 8).expect("3D flank mesh");
    assert_eq!(mesh.points_m.len(), 96);
    assert!(mesh.points_m.iter().all(|p| p.iter().all(|v| v.is_finite())));
}
