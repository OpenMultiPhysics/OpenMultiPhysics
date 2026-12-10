//! Validation checks for biomedical DEP crossover/sorting trajectories, Pennes bioheat
//! FVM convergence + CEM43 dose, and stirred baffled bioreactor correlations.

use omp::biomed::bioheat::{
    BioheatBc, BioheatMaterial, BioheatProblem, TissueGeometry, compute_cem43_minutes,
    solve_bioheat_transient, steady_cylindrical_analytical,
};
use omp::biomed::bioreactor::{
    BioreactorSpec, ImpellerType, MediaCoalescence, evaluate_bioreactor_steady,
    power_number_baffled,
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

    // CEM43: 2 min at 45 C (R=0.5 => 2 * 0.5^(43-45) = 8.0 min) + 4 min at 42 C (R=0.25 => 4 * 0.25^(43-42) = 1.0 min)
    let cem_45 = compute_cem43_minutes(&[0.0, 120.0], &[318.15, 318.15]);
    let cem_42 = compute_cem43_minutes(&[0.0, 240.0], &[315.15, 315.15]);
    assert!((cem_45 - 8.0).abs() < 1e-12);
    assert!((cem_42 - 1.0).abs() < 1e-12);
}

#[test]
fn bioreactor_kolmogorov_and_vant_riet_mass_transfer() {
    assert!(power_number_baffled(ImpellerType::Rushton6Blade, 1.0) > 65.0);
    let np_turb = power_number_baffled(ImpellerType::Rushton6Blade, 2.0e5);
    assert!((np_turb - 5.0).abs() < 0.02);

    let mut spec = BioreactorSpec::default();
    spec.coalescence = MediaCoalescence::NonCoalescing;
    let hydro = evaluate_bioreactor_steady(&spec);

    // Compute expected Rushton, Michel-Miller, Kolmogorov, and van 't Riet correlations strictly from inputs
    let t_d = spec.tank_diameter_m;
    let d_i = spec.impeller_diameter_m;
    let area = 0.25 * std::f64::consts::PI * t_d * t_d;
    let vol = area * spec.liquid_height_m;
    let n_rps = spec.speed_rpm / 60.0;
    let nu = spec.viscosity_pa_s / spec.density_kg_m3;
    let re_ex = spec.density_kg_m3 * n_rps * d_i * d_i / spec.viscosity_pa_s;
    let np_ex = 70.0 / re_ex + 5.0 * (re_ex / (re_ex + 220.0));
    let p0_ex = np_ex * spec.density_kg_m3 * n_rps.powi(3) * d_i.powi(5);
    let pg_ex = (0.72 * ((p0_ex * p0_ex * n_rps * d_i.powi(3)) / spec.gas_flow_m3_s.powf(0.56)).powf(0.45)).min(p0_ex);
    let eps_avg_ex = pg_ex / (spec.density_kg_m3 * vol);
    let eta_exact = (nu.powi(3) / eps_avg_ex).powf(0.25);
    let u_s_ex = spec.gas_flow_m3_s / area;
    let kla_exact = 0.002 * (pg_ex / vol).powf(0.7) * u_s_ex.powf(0.2);

    assert!((hydro.kolmogorov_eta_m - eta_exact).abs() / eta_exact < 1e-10);
    assert!((hydro.k_l_a_1_s - kla_exact).abs() / kla_exact < 1e-10);
    assert!(hydro.mixing_time_95_s > 0.5 && hydro.max_shear_stress_pa > 0.0);
}
