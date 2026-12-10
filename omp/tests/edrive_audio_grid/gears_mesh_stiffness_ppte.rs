//! Analytic checks for 3D involute spur/helical gear geometry, Weber–Banaschek slice-method
//! time-varying mesh stiffness, loaded STE / PPTE sensitivity to tip relief & crowning, and
//! face load distribution factor K_Hbeta under shaft misalignment.

use omp::gears::involute::{
    InvoluteGearPair, MicroGeometry, involute_flank_surface, involute_fn, involute_inv,
    solve_mesh_cycle,
};

#[test]
fn involute_geometry_mesh_stiffness_ppte_and_crowning() {
    // 1. Involute inverse round-trip check
    for deg in [14.5_f64, 20.0, 25.0, 30.0] {
        let a = deg.to_radians();
        let a_back = involute_inv(involute_fn(a));
        assert!((a_back - a).abs() < 1e-11, "inv^-1(inv({deg} deg)) mismatch");
    }

    // 2. Standard 20/40 spur gear (m = 3 mm, b = 30 mm)
    let spur = InvoluteGearPair::spur(20, 40, 3.0e-3, 30.0e-3);
    let g = spur.geometry().expect("valid spur geometry");
    assert!((g.a0_m - 0.090).abs() < 1e-9);
    assert!((g.aw_m - 0.090).abs() < 1e-9);
    assert!(g.eps_alpha > 1.55 && g.eps_alpha < 1.75, "eps_alpha = {}", g.eps_alpha);
    assert!((g.eps_beta - 0.0).abs() < 1e-12);

    // Weber-Banaschek specific mean mesh stiffness c_gamma for steel spur gears: ~12-26 N/(mm*um) = 1.2e10-2.6e10 N/m^2
    let cycle_ideal = solve_mesh_cycle(&spur, 150.0, 64, 17).expect("solve ideal spur");
    assert!(
        cycle_ideal.c_gamma_n_per_m2 > 1.0e10 && cycle_ideal.c_gamma_n_per_m2 < 3.0e10,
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
    assert!(
        cycle_mis.k_h_beta > 1.25,
        "misalignment should raise K_Hbeta > 1.25, got {}",
        cycle_mis.k_h_beta
    );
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
