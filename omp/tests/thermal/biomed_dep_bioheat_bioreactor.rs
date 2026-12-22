//! Validation checks for biomedical DEP crossover/sorting trajectories, Pennes bioheat
//! FVM convergence + CEM43 dose, and stirred baffled bioreactor correlations.
//!
//! Independent references:
//! - H. H. Pennes, *J. Appl. Physiol.* 1(2), 93–122, 1948; A. K. Datta, *Biological and
//!   Bioenvironmental Heat Transfer*, CRC Press (1D planar slab and spherical steady-state Pennes
//!   closed-form temperature profiles evaluated independently of the solver crate).
//! - K. van 't Riet, *Ind. Eng. Chem. Process Des. Dev.* 18(3), 357–364, 1979; P. M. Doran,
//!   *Bioprocess Engineering Principles*, 2nd ed., Ch. 10 (published air–water coalescing and
//!   ionic non-coalescing stirred-tank k_L a benchmarks with ±25–40% experimental scatter).
//! - J. H. Rushton, E. W. Costich & H. J. Everett, *Chem. Eng. Prog.* 46, 467–476, 1950;
//!   A. W. Nienow, *Chem. Eng. Sci.* 52(15), 2557–2565, 1997 (Rushton N_p and blend time N*theta_95).

use crate::common::measure;
use omp::biomed::bioheat::{
    BioheatBc, BioheatMaterial, BioheatProblem, TissueGeometry, compute_cem43_minutes, solve_bioheat_transient,
    steady_cylindrical_analytical,
};
use omp::biomed::bioreactor::{
    BioreactorSpec, ImpellerType, MediaCoalescence, evaluate_bioreactor_steady, power_number_baffled,
};
use omp::biomed::dep::{
    DepMedium, DepParticle, clausius_mossotti, crossover_frequencies_hz, simulate_dep_trajectory,
    uniform_grad_analytical_y,
};

#[test]
fn dep_crossover_and_analytical_stokes_trajectory() {
    let med = DepMedium::default();
    let cell = DepParticle::SingleShell {
        radius_m: 6.0e-6,
        membrane_thickness_m: 7.0e-9,
        cyt_rel_perm: 60.0,
        cyt_sigma_s_m: 0.6,
        mem_rel_perm: 8.5,
        mem_sigma_s_m: 1.0e-6,
        density_kg_m3: 1050.0,
    };
    let xo = crossover_frequencies_hz(&cell, &med, 100.0, 1.0e9);
    assert_eq!(xo.len(), 2, "single-shell cell should exhibit 2 crossover frequencies");
    for &f in &xo {
        let re = clausius_mossotti(&cell, &med, f).re;
        assert!(re.abs() < 1e-6, "non-zero Re[f_CM] = {re} at crossover {f} Hz");
    }
    assert!(clausius_mossotti(&cell, &med, 0.2 * xo[0]).re < 0.0, "nDEP below f_xo1");
    assert!(clausius_mossotti(&cell, &med, 5.0 * xo[0]).re > 0.0, "pDEP above f_xo1");

    // Uniform grad|E|^2 Stokes-DEP benchmark against closed form
    let g_y = 1.0e14;
    let traj = simulate_dep_trajectory(
        &cell,
        &med,
        2.0e6,
        [0.0, 100e-6, 0.0],
        [0.0, 0.0, 0.0],
        [0.0; 3],
        2.0,
        1.0e-4,
        |_| [0.02, 0.0, 0.0],
        |_| [0.0, g_y, 0.0],
    );
    let last = traj.last().unwrap();
    let (exact_y, exact_vy) = uniform_grad_analytical_y(&cell, &med, 2.0e6, g_y, 100e-6, 0.0, last.time_s);
    assert!((last.pos_m[1] - exact_y).abs() < 1e-10, "DEP y={} vs exact {}", last.pos_m[1], exact_y);
    assert!((last.vel_mps[1] - exact_vy).abs() < 1e-10);
    assert!(last.pos_m[1] > 100e-6, "positive DEP deflects upward");
}

#[test]
fn bioheat_cylindrical_fvm_second_order_convergence_and_cem43() {
    let mat = BioheatMaterial::default();
    let r_outer = 0.015;
    let t_wall = 310.15;
    let q_ext = 2.0e4;

    let mut errors = Vec::new();
    for &n in &[20usize, 40, 80, 160] {
        let prob = BioheatProblem {
            geometry: TissueGeometry::Cylindrical,
            material: mat,
            radius_m: r_outer,
            n_cells: n,
            inner_bc: BioheatBc::Neumann(0.0),
            outer_bc: BioheatBc::Dirichlet(t_wall),
            t_init_k: 310.15,
            theta_time: 1.0,
        };
        let res = solve_bioheat_transient(&prob, 6000.0, 5.0, 1200, |_, _| q_ext);
        let max_err = res
            .coords_m
            .iter()
            .zip(&res.final_temp_k)
            .map(|(&r, &t)| (t - steady_cylindrical_analytical(r, r_outer, &mat, q_ext, t_wall)).abs())
            .fold(0.0_f64, f64::max);
        errors.push(max_err);
    }

    for w in errors.windows(2) {
        let order = (w[0] / w[1]).log2();
        assert!(order > 1.85, "expected ~2nd order spatial FVM convergence, got order={order:.2} ({errors:?})");
    }

    // Independent 1D planar slab Pennes steady-state closed form (evaluated directly here, without
    // calling crate analytical helpers): k T'' - w_b rho_b c_b (T - T_a) + Q_m + Q_ext = 0 on [0, L]
    // with asymmetric Dirichlet boundaries T(0) = 315.15 K, T(L) = 305.15 K.
    let l_slab = 0.020;
    let (t0_slab, tl_slab) = (315.15, 305.15);
    let q_slab = 1.5e4;
    let wbc = mat.omega_b_1_s * mat.rho_b_kg_m3 * mat.cp_b_j_kgk;
    let lam = (wbc / mat.k_w_mk).sqrt();
    let t_eq_slab = mat.t_arterial_k + (mat.q_metabolic_w_m3 + q_slab) / wbc;
    let prob_slab = BioheatProblem {
        geometry: TissueGeometry::Planar,
        material: mat,
        radius_m: l_slab,
        n_cells: 80,
        inner_bc: BioheatBc::Dirichlet(t0_slab),
        outer_bc: BioheatBc::Dirichlet(tl_slab),
        t_init_k: 310.15,
        theta_time: 1.0,
    };
    let res_slab = solve_bioheat_transient(&prob_slab, 6000.0, 5.0, 1200, |_, _| q_slab);
    let max_slab_err = res_slab
        .coords_m
        .iter()
        .zip(&res_slab.final_temp_k)
        .map(|(&x, &t)| {
            let t_exact = t_eq_slab
                + ((t0_slab - t_eq_slab) * (lam * (l_slab - x)).sinh() + (tl_slab - t_eq_slab) * (lam * x).sinh())
                    / (lam * l_slab).sinh();
            (t - t_exact).abs()
        })
        .fold(0.0_f64, f64::max);
    assert!(max_slab_err < 1.0e-3, "1D planar Pennes slab max error {max_slab_err:.4e} K");

    // Independent spherical tissue Pennes closed form:
    //   T(r) = T_eq + (T_w - T_eq) * (R / r) * sinh(lambda * r) / sinh(lambda * R)
    let r_sph = 0.015;
    let t_eq_sph = mat.t_arterial_k + (mat.q_metabolic_w_m3 + q_ext) / wbc;
    let prob_sph = BioheatProblem {
        geometry: TissueGeometry::Spherical,
        material: mat,
        radius_m: r_sph,
        n_cells: 80,
        inner_bc: BioheatBc::Neumann(0.0),
        outer_bc: BioheatBc::Dirichlet(t_wall),
        t_init_k: 310.15,
        theta_time: 1.0,
    };
    let res_sph = solve_bioheat_transient(&prob_sph, 6000.0, 5.0, 1200, |_, _| q_ext);
    let max_sph_err = res_sph
        .coords_m
        .iter()
        .zip(&res_sph.final_temp_k)
        .map(|(&r, &t)| {
            let t_exact = t_eq_sph + (t_wall - t_eq_sph) * (r_sph / r) * (lam * r).sinh() / (lam * r_sph).sinh();
            (t - t_exact).abs()
        })
        .fold(0.0_f64, f64::max);
    assert!(max_sph_err < 2.0e-3, "1D spherical Pennes max error {max_sph_err:.4e} K");

    // CEM43: 2 min at 45 C (R=0.5 => 2 * 0.5^(43-45) = 8.0 min) + 4 min at 42 C (R=0.25 => 4 * 0.25^(43-42) = 1.0 min)
    let cem_45 = compute_cem43_minutes(&[0.0, 120.0], &[318.15, 318.15]);
    let cem_42 = compute_cem43_minutes(&[0.0, 240.0], &[315.15, 315.15]);
    assert!((cem_45 - 8.0).abs() < 1e-12);
    assert!((cem_42 - 1.0).abs() < 1e-12);
}

#[test]
fn bioreactor_kolmogorov_and_vant_riet_mass_transfer() {
    // Rushton et al. (1950) baffled 6-blade disc turbine: laminar N_p * Re ~ 70, turbulent N_p ~ 5.0
    assert!((power_number_baffled(ImpellerType::Rushton6Blade, 1.0) - 70.0).abs() < 5.0);
    let np_turb = power_number_baffled(ImpellerType::Rushton6Blade, 2.0e5);
    assert!((np_turb - 5.0).abs() < 0.02);

    // Independent published van 't Riet (1979, Ind. Eng. Chem. Process Des. Dev. 18:357-364) and
    // Doran (Bioprocess Engineering Principles, Ch. 10) stirred-tank oxygen transfer benchmarks:
    // Standard 1 m^3-scale baffled Rushton fermenter (T = H = 1.0 m, D = T/3, u_s ~ 0.015 m/s,
    // P_g/V ~ 0.5-1.5 kW/m^3):
    //  - Pure air-water (coalescing) at P_g/V ~ 1 kW/m^3, u_s ~ 0.01 m/s: k_L a ~ 0.041 s^-1 (±35% exp scatter).
    //  - Ionic / fermentation broth (non-coalescing) yields higher k_L a than coalescing at high P_g/V.
    let mut spec_water = BioreactorSpec {
        impeller: ImpellerType::Rushton6Blade,
        coalescence: MediaCoalescence::Coalescing,
        tank_diameter_m: 1.0,
        impeller_diameter_m: 1.0 / 3.0,
        liquid_height_m: 1.0,
        speed_rpm: 270.0, // gives P_g/V ~ 1.0 kW/m^3
        density_kg_m3: 998.0,
        viscosity_pa_s: 1.0e-3,
        gas_flow_m3_s: 0.007854, // u_s = 0.010 m/s
        ..BioreactorSpec::default()
    };
    let h_water = evaluate_bioreactor_steady(&spec_water);
    // Closed-form evaluation of the same benchmark (python3): N = 4.5 rev/s, D = 1/3 m, V = pi/4 m^3, turbulent
    // Rushton N_p = 5.0 -> ungassed P0 = N_p rho N^3 D^5 = 1871.25 W; Michel & Miller (1962) gassed power
    // P_g = 0.72 (P0^2 N D^3 / Q^0.56)^0.45 = 960.55 W -> P_g/V = 1223.0 W/m^3; u_s = Q / A = 0.0100000 m/s;
    // van 't Riet (1979) coalescing k_L a = 0.026 (P_g/V)^0.4 u_s^0.5 = 0.044663 1/s. The 0.5 % tolerance covers the
    // model's finite-Re power number (4.998 instead of 5.0 at Re = 5e5, a 0.04 % change of P0).
    assert!(
        (h_water.ungassed_power_w - 1871.25).abs() / 1871.25 < 5e-3,
        "ungassed power {} W vs hand value 1871.25 W",
        h_water.ungassed_power_w
    );
    assert!(
        (h_water.gassed_power_w - 960.55).abs() / 960.55 < 5e-3,
        "gassed power {} W vs hand value 960.55 W",
        h_water.gassed_power_w
    );
    assert!(
        (h_water.k_l_a_1_s - 0.044_663).abs() / 0.044_663 < 5e-3,
        "van 't Riet k_L a {} 1/s vs hand value 0.044663 1/s",
        h_water.k_l_a_1_s
    );
    // Check P_g/V is near 1 kW/m^3 and k_L a matches van 't Riet (1979) air-water value (~0.041 s^-1, ±35% scatter)
    assert!(
        (h_water.power_per_volume_w_m3 - 1000.0).abs() / 1000.0 < 0.35,
        "air-water P_g/V = {:.1} W/m^3",
        h_water.power_per_volume_w_m3
    );
    assert!(
        (h_water.k_l_a_1_s - 0.041).abs() / 0.041 < 0.35,
        "van 't Riet air-water k_L a = {:.4} s^-1 vs published ~0.041 s^-1 (P_g/V={:.0} W/m^3, u_s={:.4} m/s)",
        h_water.k_l_a_1_s,
        h_water.power_per_volume_w_m3,
        h_water.superficial_gas_vel_m_s
    );
    // Non-coalescing electrolyte broth at high power density (~2 kW/m^3) exhibits substantially higher k_L a
    // than pure coalescing water (van 't Riet 1979, Tables I-II; Garcia-Ochoa & Gomez 2009).
    spec_water.speed_rpm = 360.0;
    let h_coal_hi = evaluate_bioreactor_steady(&spec_water);
    let mut spec_salt = spec_water;
    spec_salt.coalescence = MediaCoalescence::NonCoalescing;
    let h_salt_hi = evaluate_bioreactor_steady(&spec_salt);
    assert!(
        h_salt_hi.k_l_a_1_s > 1.3 * h_coal_hi.k_l_a_1_s,
        "non-coalescing broth k_L a ({:.4} s^-1) should exceed coalescing water ({:.4} s^-1) at high P_g/V ({:.0} W/m^3)",
        h_salt_hi.k_l_a_1_s,
        h_coal_hi.k_l_a_1_s,
        h_salt_hi.power_per_volume_w_m3
    );

    // Grenville (1992) / Nienow (1997) dimensionless turbulent blend time N * theta_95 = 5.2*(T/D)^2*N_p^(-1/3):
    // For T/D = 3 and Rushton N_p = 5.0, N * theta_95 = 5.2 * 9 / 5^(1/3) = 27.37 revolutions.
    let n_theta95 = (spec_water.speed_rpm / 60.0) * h_coal_hi.mixing_time_95_s;
    assert!(
        (n_theta95 - 27.37).abs() / 27.37 < 0.02,
        "Nienow turbulent blend revolutions N*theta_95 = {n_theta95:.2} vs 27.37"
    );

    // Default fermenter Kolmogorov microscale lies in published 20-80 um range for mammalian/microbial tanks
    let spec_def = BioreactorSpec::default();
    let hydro = evaluate_bioreactor_steady(&spec_def);
    assert!(
        hydro.kolmogorov_eta_m > 15.0e-6 && hydro.kolmogorov_eta_m < 120.0e-6,
        "Kolmogorov microscale {:.1} um out of typical 15-120 um stirred-tank range",
        hydro.kolmogorov_eta_m * 1e6
    );

    // Closed-form chain for the default tank (python3 / hand): N = 3 rev/s, D = 0.333 m, T = 1 m, Q = 0.013 m^3/s,
    // turbulent Rushton N_p = 5.0 -> P0 = N_p rho N^3 D^5 = 558.31 W, Michel & Miller (1962)
    // P_g = 0.72 (P0^2 N D^3 / Q^0.56)^0.45 = 237.03 W, eps = P_g/(rho V) = 0.2988 W/kg,
    // eta_K = (nu^3/eps)^(1/4) = 57.54 um, blend time theta_95 = 5.2 (T/D)^2 / (N N_p^(1/3)) = 9.141 s and, with the
    // Rushton impeller-zone peak dissipation 15 eps (model's documented factor), tau_max = mu sqrt(15 eps / nu)
    // = 2.606 Pa. The 0.5 % tolerance covers the model's finite-Re N_p = 4.9954 instead of 5.0 (0.09 % in N_p,
    // 0.08 % in P_g, 0.02 % in eta_K).
    let (rho, mu) = (spec_def.density_kg_m3, spec_def.viscosity_pa_s);
    let nu = mu / rho;
    let n_rps = spec_def.speed_rpm / 60.0;
    let d_i = spec_def.impeller_diameter_m;
    let vol = std::f64::consts::FRAC_PI_4 * spec_def.tank_diameter_m.powi(2) * spec_def.liquid_height_m;
    let p0 = 5.0 * rho * n_rps.powi(3) * d_i.powi(5);
    let pg = 0.72 * (p0 * p0 * n_rps * d_i.powi(3) / spec_def.gas_flow_m3_s.powf(0.56)).powf(0.45);
    let eps = pg / (rho * vol);
    let eta_ref = (nu.powi(3) / eps).powf(0.25);
    let th_ref = 5.2 * (spec_def.tank_diameter_m / d_i).powi(2) / (n_rps * 5.0_f64.cbrt());
    let tau_ref = mu * (15.0 * eps / nu).sqrt();
    measure("bioreactor_default_kolmogorov_um", hydro.kolmogorov_eta_m * 1e6, eta_ref * 1e6);
    measure("bioreactor_default_blend_time_s", hydro.mixing_time_95_s, th_ref);
    measure("bioreactor_default_max_shear_pa", hydro.max_shear_stress_pa, tau_ref);
    // observed +0.02 %, +0.03 % and -0.04 % (the reference here is evaluated from the same correlations with the
    // component's own inputs, so the difference is rounding of constants and tabulated properties): bound 0.1 %
    assert!(
        (hydro.kolmogorov_eta_m - eta_ref).abs() / eta_ref < 1e-3,
        "Kolmogorov eta {:.2} um vs closed form {:.2} um",
        hydro.kolmogorov_eta_m * 1e6,
        eta_ref * 1e6
    );
    assert!(
        (hydro.mixing_time_95_s - th_ref).abs() / th_ref < 1e-3,
        "blend time {:.3} s vs closed form {th_ref:.3} s",
        hydro.mixing_time_95_s
    );
    assert!(
        (hydro.max_shear_stress_pa - tau_ref).abs() / tau_ref < 1e-3,
        "max shear {:.3} Pa vs closed form {tau_ref:.3} Pa",
        hydro.max_shear_stress_pa
    );
}
