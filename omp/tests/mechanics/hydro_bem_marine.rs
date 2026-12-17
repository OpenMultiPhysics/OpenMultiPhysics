//! Validation checks for the pure-Rust 3D Panel BEM solver, hydrostatics (divergence theorem
//! and large-angle GZ), Newman drift QTF, Morison member loads, and catenary mooring lines.
//!
//! Independent references:
//! - A. Hulme, "The wave forces acting on a floating hemisphere undergoing forced periodic
//!   oscillations," *J. Fluid Mech.* 121, 443–463, 1982 (A_33(0)/M = 0.830951, A_33(inf)/M = 0.5).
//! - R. C. MacCamy & R. A. Fuchs, "Wave forces on piles: a diffraction theory," USACE Beach
//!   Erosion Board Tech. Memo 69, 1954 (exact analytical Bessel surge diffraction force on a
//!   vertical circular cylinder: |F_x/A| = 4 rho g / (k^2 |H_1'(ka)|) * (1 - exp(-k d))).
//! - T. H. Havelock, "The pressure of water waves upon a fixed obstacle," *Proc. R. Soc. A* 175,
//!   409–421, 1940; H. Maruo, *J. Ship Res.* 4(3), 1–10, 1960; O. M. Faltinsen, *Sea Loads on
//!   Ships and Offshore Structures*, Cambridge Univ. Press, 1990 (exact analytical mean surge
//!   drift force on a deep-water fixed vertical cylinder: F_d/(rho g a A^2) = 0.6649 at ka = 1.0).
//! - J. N. Newman, *Marine Hydrodynamics*, MIT Press, 1977 (long-wave hydrostatic heave RAO
//!   |xi_3 / A| -> 1 and resonant single-DOF heave RAO response).

use num_complex::Complex64;
use omp::hydro::bem::{
    BemConfig, WettedMesh, compute_hydrostatics, morison_cylinder_force_per_length, newman_qtf_slow_drift,
    righting_curve_gz, solve_bem, solve_catenary_mooring,
};
use std::f64::consts::PI;

/// Independent Bessel J_n(x) and Y_n(x) series (Abramowitz & Stegun 9.1.10 / 9.1.11) for exact
/// MacCamy–Fuchs (1954) diffraction force and Havelock (1940) mean surge drift validation.
fn bessel_j(n: usize, x: f64) -> f64 {
    let mut fact_n = 1.0_f64;
    for k in 1..=n {
        fact_n *= k as f64;
    }
    let mut sum = 0.0;
    let mut term = (0.5 * x).powi(n as i32) / fact_n;
    let hx2 = 0.25 * x * x;
    for k in 0..50 {
        sum += term;
        let kf = (k + 1) as f64;
        term *= -hx2 / (kf * (kf + n as f64));
        if term.abs() < 1e-16 * sum.abs().max(1.0) {
            break;
        }
    }
    sum
}

fn bessel_y(n: usize, x: f64) -> f64 {
    const EULER_GAMMA: f64 = 0.577_215_664_901_532_9;
    let fact = |m: usize| -> f64 { (1..=m).fold(1.0_f64, |acc, v| acc * v as f64) };
    let psi = |m: usize| -> f64 { -EULER_GAMMA + (1..m).map(|j| 1.0 / j as f64).sum::<f64>() };
    let hx = 0.5 * x;
    let hx2 = hx * hx;
    let mut s1 = 0.0;
    for k in 0..n {
        s1 += fact(n - k - 1) / fact(k) * hx2.powi(k as i32);
    }
    s1 *= -hx.powi(-(n as i32)) / PI;
    let s2 = (2.0 / PI) * hx.ln() * bessel_j(n, x);
    let mut s3 = 0.0;
    for k in 0..50 {
        let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
        let term = sign * (psi(k + 1) + psi(n + k + 1)) * hx2.powi(k as i32) / (fact(k) * fact(n + k));
        s3 += term;
        if term.abs() < 1e-16 * s3.abs().max(1.0) {
            break;
        }
    }
    s3 *= -hx.powi(n as i32) / PI;
    s1 + s2 + s3
}

fn hankel2_prime(n: usize, x: f64) -> Complex64 {
    let hn = Complex64::new(bessel_j(n, x), -bessel_y(n, x));
    let hn1 = Complex64::new(bessel_j(n + 1, x), -bessel_y(n + 1, x));
    (n as f64 / x) * hn - hn1
}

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

    // 3. Hulme (1982) floating hemisphere limits, Haskind-Kochin damping identity, and heave RAO
    // Note: Floating hemisphere displaced volume V_hemi = (2/3)*pi*R^3, so A33(inf) = 0.5*rho*V_hemi = (1/3)*pi*rho*R^3,
    // half of the submerged full sphere's (2/3)*pi*rho*R^3.
    let w_lo = (0.04 * g / r).sqrt();
    let w_mid = (1.0 * g / r).sqrt();
    let w_hi = (2.0 * g / r).sqrt();
    let cfg = BemConfig {
        rho,
        g,
        free_surface: true,
        ref_point: [0.0, 0.0, -1.0],
        omegas: vec![0.0, w_lo, w_mid, w_hi, f64::INFINITY],
        ..Default::default()
    };
    let res = solve_bem(&hemi, &cfg);
    let m_disp = rho * v_exact;
    let a33_0 = res.points[0].added_mass[2][2] / m_disp;
    let a33_inf = res.points[4].added_mass[2][2] / m_disp;
    assert!((a33_0 - 0.830951).abs() < 0.025, "Hulme zero-freq A33/Mdisp = {a33_0} vs 0.830951");
    assert!((a33_inf - 0.5).abs() < 0.02, "Hulme high-freq A33/Mdisp = {a33_inf} vs 0.5");

    // Long-wave hydrostatic wave-following limit (ka = 0.04 << 1, Newman 1977 Ch. 6):
    // free-floating heave RAO |xi_3 / A| approaches 1.0 (at ka = 0.04, omega^2/omega_n^2 ~ 0.05 -> ~1.03)
    let rao_lo = res.points[1].rao[2].norm();
    assert!(
        (rao_lo - 1.0).abs() < 0.08,
        "long-wave (ka=0.04) heave RAO |xi_3/A| = {rao_lo:.4} vs hydrostatic wave-following limit 1.0"
    );

    // Near-resonance heave RAO (ka = 1.0, where omega_n = sqrt(C_33/(M+A_33)) ~ 1.02*sqrt(g/R))
    // exhibits resonant amplification (> 1.2) and matches uncoupled axisymmetric 1-DOF equation
    let pt_mid = &res.points[2];
    let rao_mid_ref = pt_mid.excitation_haskind[2]
        / Complex64::new(
            res.hydrostatics.c33 - pt_mid.omega.powi(2) * (res.hydrostatics.displaced_mass + pt_mid.added_mass[2][2]),
            pt_mid.omega * pt_mid.damping[2][2],
        );
    assert!(
        (pt_mid.rao[2] - rao_mid_ref).norm() / rao_mid_ref.norm() < 1e-6,
        "axisymmetric heave RAO mismatch: {:?} vs {:?}",
        pt_mid.rao[2],
        rao_mid_ref
    );
    assert!(
        pt_mid.rao[2].norm() > 1.2,
        "expected resonant heave amplification |RAO_3| > 1.2 near ka = 1.0, got {:.3}",
        pt_mid.rao[2].norm()
    );

    // Haskind-Kochin energy conservation & direct diffraction match at ka = 1.0, 2.0
    for idx in [2usize, 3] {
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
    let diag_fx: Vec<f64> = res.points[2..=3].iter().map(|p| p.mean_drift_fixed_surge_sway_yaw[0]).collect();
    let (arith, geom) = newman_qtf_slow_drift(&diag_fx);
    assert!((arith[0][1] - arith[1][0]).abs() < 1e-12);
    assert!((geom[0][1] - geom[1][0]).abs() < 1e-12);
}

#[test]
fn vertical_cylinder_maccamy_fuchs_diffraction_and_havelock_mean_drift() {
    // Deep-draft surface-piercing circular cylinder (radius a = 2 m, draft d = 10 m) at ka = 1.0
    // (kd = 5.0, exp(-kd) = 0.0067 -> deep-draft limit):
    // 1. MacCamy & Fuchs (1954) exact surge diffraction force per unit wave amplitude:
    //      |F_x / A| = (4 * rho * g / (k^2 * |H_1^(2)'(ka)|)) * (1 - exp(-k*d))
    // 2. Havelock (1940) / Maruo (1960) exact mean surge drift force per unit A^2:
    //      F_d / (rho * g * a * A^2) = (4 / (pi^2 * (ka)^3)) * sum_{m>=0} (1 - m(m+1)/(ka)^2)^2
    //                                  / (|H_m^(2)'(ka)|^2 * |H_{m+1}^(2)'(ka)|^2) = 0.66493 at ka = 1.0
    let a: f64 = 2.0;
    let draft: f64 = 10.0;
    let rho: f64 = 1025.0;
    let g: f64 = 9.80665;
    let ka: f64 = 1.0;
    let k = ka / a;
    let omega = (k * g).sqrt();

    // 20 azimuthal x 12 vertical layers (560 panels, k*dz = 0.42) resolves the exp(2*k*z) vertical
    // wave decay profile in the constant-panel Kochin far-field drift integral.
    let cyl = WettedMesh::spar_cylinder(a, draft, 20, 2, 12);
    let cfg = BemConfig { rho, g, free_surface: true, ref_point: [0.0, 0.0, -5.0], omegas: vec![omega], ..Default::default() };
    let res = solve_bem(&cyl, &cfg);
    let pt = &res.points[0];

    let fx_mf_exact = (4.0 * rho * g / (k * k * hankel2_prime(1, ka).norm())) * (1.0 - (-k * draft).exp());
    let fx_bem = pt.excitation_haskind[0].norm();
    // 6% tolerance covers flat-panel polygonalization (20 azimuthal segments) of the circular wall.
    assert!(
        (fx_bem - fx_mf_exact).abs() / fx_mf_exact < 0.06,
        "MacCamy-Fuchs surge excitation at ka=1.0: BEM {fx_bem:.1} N/m vs exact {fx_mf_exact:.1} N/m"
    );

    let mut sum_havelock = 0.0;
    for m in 0..10 {
        let num = (1.0 - (m * (m + 1)) as f64 / (ka * ka)).powi(2);
        let den = hankel2_prime(m, ka).norm_sqr() * hankel2_prime(m + 1, ka).norm_sqr();
        sum_havelock += num / den;
    }
    let fd_nd_exact = (4.0 / (PI * PI * ka.powi(3))) * sum_havelock;
    assert!((fd_nd_exact - 0.66493).abs() < 1e-4);
    let fd_nd_bem = pt.mean_drift_fixed_surge_sway_yaw[0] / (rho * g * a);
    // 10% tolerance covers 560-panel discretization and finite-draft truncation (exp(-kd) = 0.0067).
    assert!(
        (fd_nd_bem - fd_nd_exact).abs() / fd_nd_exact < 0.10,
        "Havelock (1940) mean surge drift F_d/(rho*g*a*A^2) at ka=1.0: BEM {fd_nd_bem:.4} vs exact {fd_nd_exact:.4}"
    );
    // Symmetry: zero mean sway drift and zero mean yaw drift moment for head waves (beta = 0)
    assert!(pt.mean_drift_fixed_surge_sway_yaw[1].abs() < 1e-4 * pt.mean_drift_fixed_surge_sway_yaw[0]);
    assert!(pt.mean_drift_fixed_surge_sway_yaw[2].abs() < 1e-4 * a * pt.mean_drift_fixed_surge_sway_yaw[0]);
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
