//! Validation checks for the pure-Rust 3D Panel BEM solver, hydrostatics (divergence theorem
//! and large-angle GZ), Newman drift QTF, Morison member loads, and catenary mooring lines.

use omp::hydro::bem::{
    BemConfig, WettedMesh, compute_hydrostatics, morison_cylinder_force_per_length, newman_qtf_slow_drift,
    righting_curve_gz, solve_bem, solve_catenary_mooring,
};
use std::f64::consts::PI;

#[test]
fn submerged_sphere_added_mass_and_convergence() {
    let r: f64 = 5.0;
    let rho: f64 = 1025.0;
    let exact = (2.0 / 3.0) * PI * rho * r.powi(3);

    let mut errs = Vec::new();
    for &(nlat, nlon) in &[(6, 12), (10, 20)] {
        let mesh = WettedMesh::full_sphere(r, nlat, nlon);
        let cfg = BemConfig { rho, free_surface: false, omegas: vec![1.0], ..Default::default() };
        let res = solve_bem(&mesh, &cfg);
        let a33 = res.points[0].added_mass[2][2];
        errs.push((a33 - exact).abs() / exact);
    }
    assert!(errs[1] < errs[0], "grid refinement must reduce error: {errs:?}");
    assert!(errs[1] < 0.05, "full sphere A33 error = {}", errs[1]);
}

#[test]
fn floating_hemisphere_hydrostatics_hulme_haskind_and_drift() {
    let r: f64 = 5.0;
    let rho: f64 = 1025.0;
    let g = 9.80665;
    let hemi = WettedMesh::hemisphere(r, 12, 24);

    // 1. Divergence theorem hydrostatics
    let hydro = compute_hydrostatics(&hemi, [0.0, 0.0, -1.0], rho, g);
    let v_exact = (2.0 / 3.0) * PI * r.powi(3);
    let awp_exact = PI * r * r;
    let c33_exact = rho * g * awp_exact;
    assert!((hydro.displaced_volume - v_exact).abs() / v_exact < 0.025);
    assert!((hydro.waterplane_area - awp_exact).abs() / awp_exact < 0.025);
    assert!((hydro.center_of_buoyancy[2] - (-0.375 * r)).abs() < 0.04);
    assert!((hydro.c33 - c33_exact).abs() / c33_exact < 0.025);
    assert!((hydro.gm_transverse - 1.0).abs() < 0.03);

    // 2. Large-angle GZ(phi) on half-submerged sphere with CoG at z = -1 m => GZ = GM * sin(phi) = sin(phi)
    let full = WettedMesh::full_sphere(r, 12, 24);
    let gz = righting_curve_gz(&full, [0.0, 0.0, -1.0], &[15.0, 30.0, 45.0], rho, g);
    for pt in &gz {
        let exact_gz = 1.0 * pt.heel_deg.to_radians().sin();
        assert!((pt.gz_m - exact_gz).abs() < 0.05, "GZ({}) = {} vs exact {}", pt.heel_deg, pt.gz_m, exact_gz);
    }

    // 3. Hulme (1982) floating hemisphere limits & Haskind-Kochin damping identity
    // Note: Floating hemisphere displaced volume V_hemi = (2/3)*pi*R^3, so A33(inf) = 0.5*rho*V_hemi = (1/3)*pi*rho*R^3,
    // half of the submerged full sphere's (2/3)*pi*rho*R^3.
    let w_mid = (1.0 * g / r).sqrt();
    let w_hi = (2.0 * g / r).sqrt();
    let cfg = BemConfig {
        rho,
        g,
        free_surface: true,
        ref_point: [0.0, 0.0, -1.0],
        omegas: vec![0.0, w_mid, w_hi, f64::INFINITY],
        ..Default::default()
    };
    let res = solve_bem(&hemi, &cfg);
    let m_disp = rho * v_exact;
    let a33_0 = res.points[0].added_mass[2][2] / m_disp;
    let a33_inf = res.points[3].added_mass[2][2] / m_disp;
    assert!((a33_0 - 0.830951).abs() < 0.025, "Hulme zero-freq A33/Mdisp = {a33_0} vs 0.830951");
    assert!((a33_inf - 0.5).abs() < 0.02, "Hulme high-freq A33/Mdisp = {a33_inf} vs 0.5");

    // Haskind-Kochin energy conservation & direct diffraction match at ka = 1.0, 2.0
    for idx in [1usize, 2] {
        let pt = &res.points[idx];
        let b33_hk = (pt.omega.powi(3) / (2.0 * rho * g.powi(3))) * pt.excitation_haskind[2].norm_sqr();
        assert!(
            (pt.damping[2][2] - b33_hk).abs() / b33_hk < 0.025,
            "Haskind B33 mismatch: bem={} vs hk={}",
            pt.damping[2][2],
            b33_hk
        );
        let diff_exc =
            (pt.excitation_haskind[2] - pt.excitation_direct[2]).norm() / pt.excitation_haskind[2].norm().max(1.0);
        assert!(diff_exc < 0.03, "Haskind vs direct diffraction mismatch = {diff_exc}");
        // Positive fixed-body mean drift in surge along +x
        assert!(pt.mean_drift_fixed_surge_sway_yaw[0] > 0.0);
    }

    // Newman slow-drift QTF matrix symmetry
    let diag_fx: Vec<f64> = res.points[1..=2].iter().map(|p| p.mean_drift_fixed_surge_sway_yaw[0]).collect();
    let (arith, geom) = newman_qtf_slow_drift(&diag_fx);
    assert!((arith[0][1] - arith[1][0]).abs() < 1e-12);
    assert!((geom[0][1] - geom[1][0]).abs() < 1e-12);
}

#[test]
fn oc4_semisub_morison_and_catenary_mooring() {
    let semi = WettedMesh::semisubmersible_oc4(3.25, 6.0, 28.8675, 20.0, 12.0, 6.0, 32, 2);
    let hydro = compute_hydrostatics(&semi, [0.0, 0.0, -13.5], 1025.0, 9.80665);
    // NREL OC4 columns + bottom heave plates analytical geometry:
    //   A_wp = pi * (3.25^2 + 3 * 6.0^2) = 372.475 m^2
    //   V    = pi * (3.25^2 * 20 + 3 * (6.0^2 * 14 + 12.0^2 * 6)) = 13556.76 m^3
    let awp_exact = PI * (3.25_f64.powi(2) + 3.0 * 6.0_f64.powi(2));
    let vol_exact = PI * (3.25_f64.powi(2) * 20.0 + 3.0 * (6.0_f64.powi(2) * 14.0 + 12.0_f64.powi(2) * 6.0));
    assert!(
        (hydro.waterplane_area - awp_exact).abs() / awp_exact < 0.015,
        "OC4 Awp={} vs {}",
        hydro.waterplane_area,
        awp_exact
    );
    assert!(
        (hydro.displaced_volume - vol_exact).abs() / vol_exact < 0.015,
        "OC4 V={} vs {}",
        hydro.displaced_volume,
        vol_exact
    );
    assert!(hydro.gm_transverse > 1.0);

    // Morison force orthogonal to member axis: parallel flow exerts 0 force; transverse checks u^2 + a
    let f_par = morison_cylinder_force_per_length(
        1025.0,
        1.0,
        2.0,
        2.0,
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 2.0],
        [0.0, 0.0, 1.0],
        [0.0; 3],
        [0.0; 3],
    );
    assert!(f_par[0].abs() + f_par[1].abs() + f_par[2].abs() < 1e-12);
    let f_perp = morison_cylinder_force_per_length(
        1025.0,
        1.0,
        2.0,
        2.0,
        [0.0, 0.0, 1.0],
        [2.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0; 3],
        [0.0; 3],
    );
    let exact_perp = 0.5 * 1025.0 * 1.0 * 2.0 * 4.0 + 1025.0 * PI * 1.0 * 2.0;
    assert!((f_perp[0] - exact_perp).abs() / exact_perp < 1e-12);

    // Grounded OC3-style catenary exact reconstruction: laid + a * acosh(1 + h/a) == x_span
    let w_sub = 777.07;
    let h = 250.0;
    let x_span = 848.67;
    let cat = solve_catenary_mooring([853.87, 0.0, -320.0], [5.2, 0.0, -70.0], 902.2, w_sub, -320.0).unwrap();
    assert!(!cat.anchor_uplift);
    assert!(cat.laid_length_on_seabed > 50.0);
    let a = cat.horizontal_tension / w_sub;
    let x_rec = cat.laid_length_on_seabed + a * (1.0 + h / a).acosh();
    assert!((x_rec - x_span).abs() < 1e-6, "reconstructed span {x_rec} vs {x_span}");

    // Taut / lifted-off catenary when x_span exceeds grounded liftoff limit (chord 901.36 m < 902.2 m)
    let cat_taut = solve_catenary_mooring([866.0, 0.0, -320.0], [0.0, 0.0, -70.0], 902.2, w_sub, -320.0).unwrap();
    assert!(cat_taut.anchor_uplift && cat_taut.vertical_tension_anchor > 100.0);
}
