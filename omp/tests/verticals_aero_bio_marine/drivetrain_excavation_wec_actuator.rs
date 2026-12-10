//! Validation checks for McKyes–Ali 3D soil wedge Rankine passive limit, IEC 61400-1
//! Kaimal PSD integral & Shinozuka wind synthesis, Kruhöffer–Loos WEC energy density, and
//! robotics actuator reducer thermal derating envelope.

use omp::drivetrain::actuator::{ActuatorReducer, MotorThermalModel, simulate_actuator_duty_cycle};
use omp::drivetrain::excavation::{BladeTool, SoilProps, mckyes_ali_3d_force, simulate_dig_cycle};
use omp::drivetrain::wind_wec::{
    KaimalWindParams, WecContactSpec, iec_turbulence_length_scale_m, kaimal_psd_u,
    simulate_wec_transient, synthesize_kaimal_wind,
};

#[test]
fn mckyes_ali_recovers_2d_rankine_and_3d_end_effects() {
    let soil = SoilProps {
        rho_kg_m3: 1800.0,
        cohesion_pa: 0.0,
        phi_deg: 30.0,
        delta_deg: 0.0,
        adhesion_pa: 0.0,
        surcharge_pa: 0.0,
        gravity_mps2: 9.81,
    };
    let wide = BladeTool { width_m: 1.0e6, depth_m: 0.5, rake_deg: 90.0, speed_mps: 0.0 };
    let res_2d = mckyes_ali_3d_force(&soil, &wide);
    let kp = (45.0_f64 + 15.0).to_radians().tan().powi(2);
    let exact_2d = 0.5 * soil.unit_weight_n_m3() * wide.width_m * wide.depth_m.powi(2) * kp;
    assert!((res_2d.horizontal_draft_n - exact_2d).abs() / exact_2d < 1e-4);
    assert!((res_2d.failure_angle_beta_deg - 30.0).abs() < 0.05);

    // Narrow 3D blade has higher effective dimensionless force factor N_gamma than infinite 2D wall
    let narrow = BladeTool { width_m: 0.4, ..wide };
    let res_3d = mckyes_ali_3d_force(&soil, &narrow);
    assert!(res_3d.n_gamma > res_2d.n_gamma);

    // Dig-cycle energy audit directly verified from McKyes-Ali wedge resistance * speed + gravitational lift
    let loam = SoilProps::loam();
    let prof = vec![(0.0, 0.0, 0.0, 0.0), (1.0, 0.3, 1.2, 0.0), (2.0, 0.3, 1.2, 1.0)];
    let (_, sum) = simulate_dig_cycle(&loam, 2.2, 55.0, 3.0, 0.80, &prof);
    let fh_1 = mckyes_ali_3d_force(&loam, &BladeTool { width_m: 2.2, depth_m: 0.3, rake_deg: 55.0, speed_mps: 1.2 }).horizontal_draft_n;
    // Step 1: avg(0, fh_1*1.2)*1.0; Step 2: fh_1*1.2*1.0 => total cutting energy = 1.5 * fh_1 * 1.2
    let expected_cut_j = 1.5 * fh_1 * 1.2;
    let v_step1 = 0.5 * (0.0 + 0.3) * 0.5 * (0.0 + 1.2) * 2.2; // trapezoidal swept volume in step 1 = 0.198 m^3
    let v_step2 = v_step1 + 0.3 * 1.2 * 2.2;                   // swept volume in step 2 = 0.990 m^3
    let expected_lift_j = 0.5 * (v_step2 * loam.rho_kg_m3 * loam.gravity_mps2 * 1.0) * 1.0;
    assert!((sum.cutting_energy_j - expected_cut_j).abs() / expected_cut_j < 1e-9);
    assert!((sum.lifting_energy_j - expected_lift_j).abs() / expected_lift_j < 1e-9);
    assert!((sum.total_mechanical_energy_j - (expected_cut_j + expected_lift_j)).abs() < 1e-6);
    assert!((sum.electrical_battery_energy_j - (expected_cut_j + expected_lift_j) / 0.80).abs() < 1e-6);
}

#[test]
fn kaimal_psd_integral_and_wec_sliding_energy() {
    let v_hub = 12.0;
    let l_u = 8.1 * iec_turbulence_length_scale_m(90.0);
    let sigma = 1.8;
    let n = 4000;
    let (f_min, f_max): (f64, f64) = (1e-5, 500.0);
    let log_step = (f_max / f_min).ln() / (n as f64);
    let mut variance = 0.0;
    for i in 0..n {
        let fa = f_min * (log_step * i as f64).exp();
        let fb = f_min * (log_step * (i + 1) as f64).exp();
        variance += kaimal_psd_u(0.5 * (fa + fb), v_hub, l_u, sigma) * (fb - fa);
    }
    assert!((variance - sigma * sigma).abs() / (sigma * sigma) < 2e-3);

    // Synthesized wind record has mean near V_hub and bounded positive turbulence
    let ws = synthesize_kaimal_wind(&KaimalWindParams::default(), 60.0, 0.05);
    assert!((ws.mean_mps - v_hub).abs() < 1.2);
    assert!(ws.std_mps > 0.3);

    // WEC closed-form constant-load / constant-slip check computed directly from Hertz line-contact inputs
    let spec = WecContactSpec::default();
    let hist_steady: Vec<_> = (0..=100).map(|k| (0.01 * k as f64, 30_000.0, 0.2, 1500.0)).collect();
    let (_, sum_s) = simulate_wec_transient(&spec, &hist_steady);
    let e_eff = spec.e_steel_pa / (1.0 - spec.nu_steel * spec.nu_steel);
    let gamma = spec.element_diameter_m / spec.pitch_diameter_m;
    let r_x = 0.5 * spec.element_diameter_m * (1.0 - gamma);
    let q_elem = 0.35 * 30_000.0;
    let p0_exact = ((q_elem / spec.roller_length_m) * e_eff / (2.0 * std::f64::consts::PI * r_x)).sqrt();
    let exact_ef = spec.friction_coeff * p0_exact * 0.2 * 1.0;
    assert!((sum_s.peak_hertz_pressure_pa - p0_exact).abs() / p0_exact < 1e-10);
    assert!((sum_s.total_frictional_energy_density_j_m2 - exact_ef).abs() / exact_ef < 1e-10);

    let hist_lvrt: Vec<_> = (0..=100)
        .map(|k| (0.01 * k as f64, 65_000.0, 1.8, 1500.0))
        .collect();
    let (_, sum_f) = simulate_wec_transient(&spec, &hist_lvrt);
    assert!(sum_f.total_frictional_energy_density_j_m2 > 5.0 * sum_s.total_frictional_energy_density_j_m2);
}

#[test]
fn robotics_actuator_reflected_inertia_and_thermal_derating() {
    let red = ActuatorReducer::harmonic_80_to_1();
    assert!((red.reflected_inertia_kg_m2() - (80.0 * 80.0 * red.j_motor_kg_m2 + red.j_gear_out_kg_m2)).abs() < 1e-12);

    let th = MotorThermalModel::default();
    let (_tm_cont, to_cont) = th.continuous_torque_limit(&red);
    // Run steady continuous torque for 8000 s (> 12 * thermal time constants): winding temp converges to T_w,max
    let steady_traj: Vec<_> = (0..=4000).map(|k| (2.0 * k as f64, to_cont, 1.0)).collect();
    let (_, sum_cont) = simulate_actuator_duty_cycle(&red, &th, &steady_traj, th.t_amb_k);
    assert!(
        (sum_cont.final_winding_temp_k - th.t_winding_max_k).abs() < 0.05,
        "steady continuous temp {} vs limit {}",
        sum_cont.final_winding_temp_k,
        th.t_winding_max_k
    );

    // Intermittent burst exceeds continuous torque transiently yet stays feasible thermally
    let burst_traj: Vec<_> = (0..=200)
        .map(|k| {
            let t = 0.05 * (k as f64);
            let tau = if t < 1.5 { 1.6 * to_cont } else { 0.3 * to_cont };
            (t, tau, 1.5)
        })
        .collect();
    let (_, sum_burst) = simulate_actuator_duty_cycle(&red, &th, &burst_traj, th.t_amb_k);
    assert!(sum_burst.thermally_feasible);
}
