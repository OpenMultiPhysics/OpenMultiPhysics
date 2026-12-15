//! Analytic checks for open ISO 6336-style Hertzian flank contact stress, Lewis/Dolan-Broghamer
//! tooth-root bending stress, FZG Type-C back-to-back gear preset, Palmgren-Miner duty-cycle
//! fatigue life via `omp::life`, and coupled gear + EM NVH Campbell order tracking.

use omp::gears::involute::{InvoluteGearPair, solve_mesh_cycle};
use omp::gears::iso6336::{
    RatingOptions, ev_helical_input_stage_preset, fzg_type_c_preset, gear_fatigue_life_from_duty,
    rate_gear_pair,
};
use omp::gears::nvh::{
    EdriveHousingAcousticModel, OrderExcitation, PwmSidebandExcitation, compute_edrive_nvh_campbell,
    gear_mesh_order_excitations,
};
use std::f64::consts::PI;

#[test]
fn iso6336_hertz_identity_scaling_fzg_and_nvh_campbell() {
    // 1. Exact Hertz cylinder-on-cylinder identity at unit factors (beta = 0, K = 1)
    let spur = InvoluteGearPair::spur(20, 40, 3.0e-3, 25.0e-3);
    let g = spur.geometry().unwrap();
    let torque = 120.0;
    let opts_unit = RatingOptions {
        k_a: 1.0,
        k_v_override: Some(1.0),
        k_h_beta_override: Some(1.0),
        k_h_alpha: 1.0,
        k_f_alpha: 1.0,
        ..RatingOptions::default()
    };
    let r1 = rate_gear_pair(&spur, torque, 1500.0, opts_unit).expect("rate spur");

    // Direct Hertz pitch-point pressure: p0 = sqrt(Fn * E* / (pi * b * rho_eq))
    let fn_load = r1.ft_n / g.alpha_t_rad.cos();
    let e_star = 1.0 / (2.0 * (1.0 - spur.mat1.nu.powi(2)) / spur.mat1.e_pa);
    let rho1 = g.rw1_m * g.alpha_wt_rad.sin();
    let rho2 = g.rw2_m * g.alpha_wt_rad.sin();
    let rho_eq = (rho1 * rho2) / (rho1 + rho2);
    let p_hertz_single = (fn_load * e_star / (PI * spur.face_width_m * rho_eq)).sqrt();
    let expected_sigma_h = p_hertz_single * r1.z_eps;
    let rel_err = (r1.sigma_h_pa - expected_sigma_h).abs() / expected_sigma_h;
    assert!(
        rel_err < 1e-6,
        "Hertz contact stress must match analytical pitch-point Hertz pressure: got {:.3e}, expected {:.3e} (rel_err {:.2e})",
        r1.sigma_h_pa,
        expected_sigma_h,
        rel_err
    );

    // 2. Scaling laws at 4x torque: sigma_H scales by sqrt(4) = 2x, sigma_F scales by 4x
    let r4 = rate_gear_pair(&spur, 4.0 * torque, 1500.0, opts_unit).expect("rate 4x torque");
    assert!(((r4.sigma_h_pa / r1.sigma_h_pa) - 2.0).abs() < 1e-6);
    assert!(((r4.bending_pinion.sigma_f_pa / r1.bending_pinion.sigma_f_pa) - 4.0).abs() < 1e-6);

    // 3. FZG Type-C back-to-back test gear preset check (a_w = 91.5 mm)
    let fzg = fzg_type_c_preset();
    let gf = fzg.geometry().expect("FZG geometry");
    assert!(
        (gf.aw_m - 0.0915).abs() < 1.0e-4,
        "FZG Type-C working center distance must be ~91.5 mm, got {:.3} mm",
        gf.aw_m * 1e3
    );
    // Independent open analytical Hertzian / ISO 6336 calculation at FZG load stage 8 (T1 = 239 N*m, 2174 rpm)
    let t_fzg = 239.0;
    let r_fzg = rate_gear_pair(&fzg, t_fzg, 2174.0, RatingOptions::default()).expect("rate FZG");
    let d1_fzg = fzg.z1 as f64 * fzg.module_n_m;
    let u_fzg = fzg.z2 as f64 / fzg.z1 as f64;
    let ft_fzg = 2.0 * t_fzg / d1_fzg;
    let zh_analytic = (2.0 * gf.alpha_wt_rad.cos()
        / (gf.alpha_t_rad.cos().powi(2) * gf.alpha_wt_rad.sin()))
        .sqrt();
    let ze_analytic = (fzg.mat1.e_pa / (2.0 * PI * (1.0 - fzg.mat1.nu.powi(2)))).sqrt();
    let zeps_analytic = ((4.0 - gf.eps_alpha) / 3.0).sqrt();
    let sigma_h0_analytic = zh_analytic
        * ze_analytic
        * zeps_analytic
        * ((ft_fzg / (d1_fzg * fzg.face_width_m)) * (u_fzg + 1.0) / u_fzg).sqrt();
    let sigma_h_analytic = sigma_h0_analytic
        * (r_fzg.k_a * r_fzg.k_v * r_fzg.k_h_beta * r_fzg.k_h_alpha).sqrt();
    assert!(
        (r_fzg.sigma_h0_pa - sigma_h0_analytic).abs() / sigma_h0_analytic < 1e-4,
        "FZG stage 8 nominal sigma_H0 mismatch: got {:.3e}, analytic {:.3e}",
        r_fzg.sigma_h0_pa,
        sigma_h0_analytic
    );
    assert!(
        (r_fzg.sigma_h_pa - sigma_h_analytic).abs() / sigma_h_analytic < 1e-2,
        "FZG stage 8 design sigma_H mismatch: got {:.3e}, analytic {:.3e}",
        r_fzg.sigma_h_pa,
        sigma_h_analytic
    );
    assert!(
        r_fzg.k_v >= 1.0 && r_fzg.k_v < 1.25 && r_fzg.sigma_h0_pa > 1.32e9 && r_fzg.sigma_h0_pa < 1.40e9,
        "FZG stage 8 nominal Hertz stress should be ~1.36 GPa with mild K_v: sigma_H0={:.3} GPa, K_v={:.3}",
        r_fzg.sigma_h0_pa * 1e-9,
        r_fzg.k_v
    );
    assert!(
        r_fzg.bending_pinion.y_f > 2.1 && r_fzg.bending_pinion.y_f < 2.9,
        "FZG Type-C pinion Y_F expected ~2.48, got {:.3}",
        r_fzg.bending_pinion.y_f
    );
    assert!(
        r_fzg.bending_pinion.y_s > 1.5 && r_fzg.bending_pinion.y_s < 2.1,
        "FZG Type-C pinion Y_S expected ~1.80, got {:.3}",
        r_fzg.bending_pinion.y_s
    );

    // 4. EV helical reducer duty-cycle Palmgren-Miner fatigue life verified against closed-form Basquin/Haibach
    let ev_gear = ev_helical_input_stage_preset();
    let n = 400usize;
    let dt = 0.05;
    let torque_hist: Vec<f64> = (0..n)
        .map(|i| if i < n / 2 { 240.0 } else { 120.0 })
        .collect();
    let speed_hist = vec![4500.0; n];
    let fat_opts = RatingOptions::default();
    let fat = gear_fatigue_life_from_duty(&ev_gear, &torque_hist, &speed_hist, dt, fat_opts)
        .expect("gear fatigue life");
    assert!((fat.pinion_cycles - ((n - 1) as f64) * (4500.0 / 60.0) * dt).abs() < 1e-9);

    // Closed-form Basquin + Haibach Miner sum check: sum_i (dn_i / N_i)
    let r_ref = rate_gear_pair(&ev_gear, 240.0, 4500.0, fat_opts).expect("ref EV gear rating");
    let basquin_haibach_n = |s: f64, s1: f64, n1: f64, s2: f64, n2: f64| -> f64 {
        let b_exp = (s2 / s1).ln() / (n2 / n1).ln();
        let k_exp = -1.0 / b_exp;
        if s >= s2 {
            (n2 * (s / s2).powf(1.0 / b_exp)).max(0.5)
        } else {
            n2 * (s / s2).powf(-(2.0 * k_exp - 1.0))
        }
    };
    let dn_step = (4500.0 / 60.0) * dt;
    let mut expected_dmg_f = 0.0;
    let mut expected_dmg_h = 0.0;
    for (i, &t_i) in torque_hist.iter().enumerate() {
        let w = if i == 0 || i == n - 1 { 0.5 } else { 1.0 };
        let sf = r_ref.bending_pinion.sigma_f_pa * (t_i / 240.0);
        let sh = r_ref.sigma_h_pa * (t_i / 240.0).sqrt();
        expected_dmg_f += (dn_step * w)
            / basquin_haibach_n(sf, 2.0 * ev_gear.mat1.sigma_fp_pa, 1.0e3, ev_gear.mat1.sigma_fp_pa, 3.0e6);
        expected_dmg_h += (dn_step * w)
            / basquin_haibach_n(sh, 1.6 * ev_gear.mat1.sigma_hp_pa, 1.0e5, ev_gear.mat1.sigma_hp_pa, 5.0e7);
    }
    assert!(
        (fat.damage_bending - expected_dmg_f).abs() / expected_dmg_f.max(1e-30) < 1e-6,
        "Miner bending damage mismatch: got {:.6e}, closed-form Basquin {:.6e}",
        fat.damage_bending,
        expected_dmg_f
    );
    assert!(
        (fat.damage_contact - expected_dmg_h).abs() / expected_dmg_h.max(1e-30) < 1e-6,
        "Miner contact damage mismatch: got {:.6e}, closed-form Basquin {:.6e}",
        fat.damage_contact,
        expected_dmg_h
    );

    // 5. Gear + EM harmonic NVH Campbell waterfall & psychoacoustics
    let mesh = solve_mesh_cycle(&ev_gear, 120.0, 64, 21).expect("ev gear mesh cycle");
    let mut orders = gear_mesh_order_excitations(&mesh, ev_gear.z1, 2);
    orders.push(OrderExcitation { order: 8.0, force_amplitude_n: 35.0, phase_rad: 0.0 }); // 2p EM order
    let camp = compute_edrive_nvh_campbell(
        &EdriveHousingAcousticModel::default(),
        &orders,
        Some(PwmSidebandExcitation { f_sw_hz: 10_000.0, pole_pairs: 4, sideband_force_n: 8.0 }),
        1000.0,
        6000.0,
        21,
        0.5,
        16_000.0,
    )
    .expect("Campbell NVH");
    assert_eq!(camp.rpm_axis.len(), 21);
    assert!(camp.peak_spl_dba.is_finite() && camp.peak_spl_dba > 20.0);
    assert!(camp.loudness.loudness_sone >= 0.0 && camp.loudness.loudness_sone.is_finite());
    assert!(camp.sharpness_acum.is_finite() && camp.roughness_asper.is_finite());
    assert!(!camp.order_tracking.rpm_axis.is_empty());
}
