//! Validation checks for McKyes–Ali 3D soil wedge passive earth-pressure limits (Rankine 1857,
//! Coulomb 1776), IEC 61400-1 Kaimal PSD integral & Shinozuka wind synthesis, Johnson (1985)
//! Hertzian line contact + ISO 281 roller bearing rating life + Kruhöffer–Loos (2017) WEC
//! frictional energy density, and robotics actuator reducer thermal derating envelope.
//!
//! Independent references:
//! - B. M. Das, *Principles of Geotechnical Engineering*, 8th ed., Ch. 13 (Rankine c-phi passive
//!   earth pressure and Coulomb passive wall-friction coefficient K_p(phi, delta)).
//! - K. L. Johnson, *Contact Mechanics*, Cambridge Univ. Press, 1985, Eq. (4.39) (Hertzian line
//!   contact peak pressure p_0 = sqrt(q' E* / (pi R*))).
//! - T. A. Harris & M. N. Kotzalas, *Essential Concepts of Bearing Technology*, 5th ed., Ch. 11
//!   (ISO 281 roller-bearing rating life L_10 = (C/P)^(10/3)).
//! - W. Kruhöffer & J. Loos, *Tribol. Trans.* 60(3), 516–529, 2017 (WEC sliding energy density).

use omp::drivetrain::actuator::{ActuatorReducer, MotorThermalModel, simulate_actuator_duty_cycle};
use omp::drivetrain::excavation::{BladeTool, SoilProps, mckyes_ali_3d_force, simulate_dig_cycle};
use omp::drivetrain::wind_wec::{
    KaimalWindParams, WecContactSpec, hertz_max_pressure_pa, iec_turbulence_length_scale_m, kaimal_psd_u,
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

    // Independent textbook benchmark 1: Coulomb (1776) passive earth-pressure coefficient with wall
    // friction (vertical wall alpha = 90 deg, horizontal backfill, phi = 30 deg, delta = 15 deg;
    // Das, Principles of Geotechnical Engineering, Ch. 13):
    //   K_p = cos^2(phi) / [cos(delta) * (1 - sqrt(sin(phi+delta)*sin(phi)/cos(delta)))^2] = 4.97650
    let phi_r = 30.0_f64.to_radians();
    let del_r = 15.0_f64.to_radians();
    let kp_coulomb =
        phi_r.cos().powi(2) / (del_r.cos() * (1.0 - ((phi_r + del_r).sin() * phi_r.sin() / del_r.cos()).sqrt()).powi(2));
    assert!((kp_coulomb - 4.97650).abs() < 1e-4);
    let soil_fric = SoilProps { delta_deg: 15.0, ..soil };
    let wall_1m = BladeTool { width_m: 1.0e6, depth_m: 1.0, rake_deg: 90.0, speed_mps: 0.0 };
    let res_coulomb = mckyes_ali_3d_force(&soil_fric, &wall_1m);
    let p_coulomb_exact = 0.5 * soil_fric.unit_weight_n_m3() * wall_1m.width_m * wall_1m.depth_m.powi(2) * kp_coulomb;
    let fh_coulomb_exact = p_coulomb_exact * del_r.cos();
    assert!(
        (res_coulomb.total_force_n - p_coulomb_exact).abs() / p_coulomb_exact < 1e-3,
        "Coulomb passive total force {} vs exact {}",
        res_coulomb.total_force_n,
        p_coulomb_exact
    );
    assert!(
        (res_coulomb.horizontal_draft_n - fh_coulomb_exact).abs() / fh_coulomb_exact < 1e-3,
        "Coulomb passive horizontal force {} vs exact {}",
        res_coulomb.horizontal_draft_n,
        fh_coulomb_exact
    );

    // Independent textbook benchmark 2: Rankine cohesive-frictional (c-phi) soil with surcharge
    // (phi = 30 deg -> K_p = 3, c = 10 kPa, q = 5 kPa, gamma = 1800*9.81 = 17658 N/m^3, d = 1.0 m):
    //   P_p / w = 0.5 * gamma * d^2 * K_p + q * d * K_p + 2 * c * d * sqrt(K_p) = 76128.02 N/m
    let soil_cphi = SoilProps { cohesion_pa: 10_000.0, surcharge_pa: 5_000.0, ..soil };
    let res_cphi = mckyes_ali_3d_force(&soil_cphi, &wall_1m);
    let pp_per_m = 0.5 * soil_cphi.unit_weight_n_m3() * kp + 5_000.0 * kp + 2.0 * 10_000.0 * kp.sqrt();
    let exact_cphi = pp_per_m * wall_1m.width_m;
    assert!(
        (res_cphi.horizontal_draft_n - exact_cphi).abs() / exact_cphi < 1e-3,
        "Rankine c-phi passive force {} vs exact {}",
        res_cphi.horizontal_draft_n,
        exact_cphi
    );

    // Narrow 3D blade has higher effective dimensionless force factor N_gamma than infinite 2D wall
    let narrow = BladeTool { width_m: 0.4, ..wide };
    let res_3d = mckyes_ali_3d_force(&soil, &narrow);
    assert!(res_3d.n_gamma > res_2d.n_gamma);

    // Dig-cycle energy audit directly verified from McKyes-Ali wedge resistance * speed + gravitational lift
    let loam = SoilProps::loam();
    let prof = vec![(0.0, 0.0, 0.0, 0.0), (1.0, 0.3, 1.2, 0.0), (2.0, 0.3, 1.2, 1.0)];
    let (_, sum) = simulate_dig_cycle(&loam, 2.2, 55.0, 3.0, 0.80, &prof);
    let fh_1 = mckyes_ali_3d_force(&loam, &BladeTool { width_m: 2.2, depth_m: 0.3, rake_deg: 55.0, speed_mps: 1.2 })
        .horizontal_draft_n;
    // Step 1: avg(0, fh_1*1.2)*1.0; Step 2: fh_1*1.2*1.0 => total cutting energy = 1.5 * fh_1 * 1.2
    let expected_cut_j = 1.5 * fh_1 * 1.2;
    let v_step1 = 0.5 * (0.0 + 0.3) * 0.5 * (0.0 + 1.2) * 2.2; // trapezoidal swept volume in step 1 = 0.198 m^3
    let v_step2 = v_step1 + 0.3 * 1.2 * 2.2; // swept volume in step 2 = 0.990 m^3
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

    // Independent Hertzian line-contact textbook benchmark (Johnson, Contact Mechanics, 1985, Eq. 4.39):
    // Steel roller (D = 20 mm -> R* = 10 mm on flat raceway d_m -> inf, l = 20 mm, E = 207 GPa, nu = 0.30)
    // under Q = 10 kN (q' = 500 kN/m): E* = E / (2*(1 - nu^2)) = 113.736 GPa,
    // p_0 = sqrt(q' * E* / (pi * R*)) = 1.34541 GPa.
    let spec_flat = WecContactSpec {
        element_diameter_m: 0.020,
        pitch_diameter_m: 1.0e6,
        roller_length_m: 0.020,
        e_steel_pa: 207.0e9,
        nu_steel: 0.30,
        ..WecContactSpec::default()
    };
    let e_star = 207.0e9 / (2.0 * (1.0 - 0.30_f64.powi(2)));
    let p0_johnson = ((10_000.0 / 0.020) * e_star / (std::f64::consts::PI * 0.010)).sqrt();
    let p0_got = hertz_max_pressure_pa(&spec_flat, 10_000.0);
    assert!(
        (p0_got - p0_johnson).abs() / p0_johnson < 1e-4,
        "Hertz line-contact pressure {:.4e} Pa vs Johnson Eq. (4.39) {:.4e} Pa",
        p0_got,
        p0_johnson
    );

    // Independent ISO 281 roller-bearing rating life benchmark (Harris & Kotzalas, Ch. 11):
    // C = 350 kN, constant radial load P = 35 kN (C/P = 10) at 1500 rpm =>
    // L_10 = (C/P)^(10/3) = 10^(10/3) = 2154.4347 Mrev, L_10h = 1e6 * L_10 / (60 * 1500) = 23938.16 h.
    let spec = WecContactSpec::default();
    let hist_iso: Vec<_> = (0..=100).map(|k| (0.01 * k as f64, 35_000.0, 0.2, 1500.0)).collect();
    let (_, sum_s) = simulate_wec_transient(&spec, &hist_iso);
    let l10_exact = 10.0_f64.powf(10.0 / 3.0);
    let l10h_exact = 1.0e6 * l10_exact / (60.0 * 1500.0);
    assert!(
        (sum_s.iso281_l10_mrev - l10_exact).abs() / l10_exact < 1e-6,
        "ISO 281 L10 {} vs exact {} Mrev",
        sum_s.iso281_l10_mrev,
        l10_exact
    );
    assert!(
        (sum_s.iso281_l10_hours - l10h_exact).abs() / l10h_exact < 1e-6,
        "ISO 281 L10h {} vs exact {} h",
        sum_s.iso281_l10_hours,
        l10h_exact
    );
    // Steady rolling under 35 kN yields typical cylindrical-roller Hertz pressure ~0.8-1.5 GPa
    // and sliding energy density E_f = mu * p_0 * v_slip * T
    assert!(
        sum_s.peak_hertz_pressure_pa > 0.7e9 && sum_s.peak_hertz_pressure_pa < 1.6e9,
        "expected typical bearing Hertz pressure 0.7-1.6 GPa, got {:.3e} Pa",
        sum_s.peak_hertz_pressure_pa
    );
    let exact_ef = spec.friction_coeff * sum_s.peak_hertz_pressure_pa * 0.2 * 1.0;
    assert!((sum_s.total_frictional_energy_density_j_m2 - exact_ef).abs() / exact_ef < 1e-10);

    let hist_lvrt: Vec<_> = (0..=100).map(|k| (0.01 * k as f64, 65_000.0, 1.8, 1500.0)).collect();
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
