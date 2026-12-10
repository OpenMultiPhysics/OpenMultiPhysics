//! Validation checks for parametric 2D rotor/stator templates (IPM V-magnet, SynRM multi-layer
//! flux barriers, EESM wound rotor + damper bars, SRM doubly-slotted) and the open ORNL 2010
//! Prius IPM benchmark torque, base speed, power, and MTPA/FW/MTPV efficiency map.

use omp::mag::templates::{
    compute_template_eff_map, eesm_automotive_preset, ipm_800v_sic_drive_preset,
    ornl_2010_prius_ipm, srm_12_8_preset, synrm_3barrier_preset,
};
use omp::studies::effmap::EffMapSettings;
use std::f64::consts::PI;

#[test]
fn ornl_2010_prius_ipm_and_machine_templates() {
    // 1. ORNL 2010 Prius IPM 2D geometry & MTPA/FW/MTPV efficiency map
    let (prius, lim_650) = ornl_2010_prius_ipm();
    let regions = prius.build_regions_2d();
    // Stator air + stator core + 6 phase belts + rotor air + rotor core + 16 V-magnet bars = 26 regions
    assert_eq!(regions.len(), 26, "expected 26 painter's-order regions for 8-pole V-IPM");
    let pm_count = regions.iter().filter(|r| r.name.starts_with("pm_")).count();
    assert_eq!(pm_count, 16, "8 poles x 2 V-bars = 16 magnet regions");

    let settings = EffMapSettings { speed_max_rpm: 13_500.0, n_speed: 25, n_torque: 21 };
    let rep_650 = compute_template_eff_map(prius.to_pmsm_spec(), lim_650.clone(), &settings)
        .expect("Prius 650 V eff map");

    // Independent analytical d-q MTPA equations from ORNL 2010 Prius parameters:
    //   sin(gamma) = (-psi_f + sqrt(psi_f^2 + 8*dL^2*I^2)) / (4*dL*I)
    //   T_mtpa     = 1.5 * p * (psi_f * i_q + (L_d - L_q) * i_d * i_q)
    //   base speed from |R_s i + j*w_e*psi|^2 = v_max^2
    let p_pairs = prius.pole_pairs as f64;
    let dl = prius.lq_h - prius.ld_h;
    let i_max = lim_650.i_max;
    let sin_g = (-prius.psif_wb
        + (prius.psif_wb.powi(2) + 8.0 * dl * dl * i_max * i_max).sqrt())
        / (4.0 * dl * i_max);
    let cos_g = (1.0 - sin_g * sin_g).sqrt();
    let id_mtpa = -i_max * sin_g;
    let iq_mtpa = i_max * cos_g;
    let t_mtpa_analytic = 1.5 * p_pairs * (prius.psif_wb * iq_mtpa - dl * id_mtpa * iq_mtpa);
    let psid = prius.psif_wb + prius.ld_h * id_mtpa;
    let psiq = prius.lq_h * iq_mtpa;
    let v_max_650 = lim_650.v_max();
    let qa = psid * psid + psiq * psiq;
    let qb = 2.0 * prius.rs_ohm * t_mtpa_analytic / (1.5 * p_pairs);
    let qc = prius.rs_ohm.powi(2) * i_max * i_max - v_max_650 * v_max_650;
    let w_base_650 = ((-qb + (qb * qb - 4.0 * qa * qc).sqrt()) / (2.0 * qa)) / p_pairs;
    let rpm_base_650 = w_base_650 * 60.0 / (2.0 * PI);
    let p_base_650 = t_mtpa_analytic * w_base_650;

    // Tight (< 2%) agreement with analytical d-q MTPA equations, and (< 5%) vs ORNL 207 Nm / 3000 rpm benchmark
    assert!(
        (rep_650.peak_torque_nm - t_mtpa_analytic).abs() / t_mtpa_analytic < 0.01
            && (rep_650.peak_torque_nm - 207.0).abs() / 207.0 < 0.03,
        "ORNL Prius peak torque: got {:.2} N*m, analytic MTPA {:.2} N*m (ORNL ref 207 N*m)",
        rep_650.peak_torque_nm,
        t_mtpa_analytic
    );
    assert!(
        (rep_650.base_speed_rpm - rpm_base_650).abs() / rpm_base_650 < 0.02
            && (rep_650.base_speed_rpm - 3000.0).abs() / 3000.0 < 0.05,
        "ORNL Prius base speed: got {:.1} rpm, analytic {:.1} rpm (ORNL ref ~3000 rpm)",
        rep_650.base_speed_rpm,
        rpm_base_650
    );
    let p_at_base_sim = rep_650.map.drive.torque_envelope(w_base_650).1 * w_base_650;
    assert!(
        (p_at_base_sim - p_base_650).abs() / p_base_650 < 0.015
            && (p_at_base_sim - 64.0e3).abs() / 64.0e3 < 0.05,
        "ORNL Prius base-speed power: got {:.2} kW, analytic {:.2} kW",
        p_at_base_sim * 1e-3,
        p_base_650 * 1e-3
    );
    // Exact analytical peak shaft power along the current-limit / voltage-limit FW envelope
    let mut p_peak_analytic = p_base_650;
    for k in 0..=200 {
        let gamma = sin_g.asin() + (0.5 * PI - 0.02 - sin_g.asin()) * k as f64 / 200.0;
        let id = -i_max * gamma.sin();
        let iq = i_max * gamma.cos();
        let te = 1.5 * p_pairs * (prius.psif_wb * iq - dl * id * iq);
        let pd = prius.psif_wb + prius.ld_h * id;
        let pq = prius.lq_h * iq;
        let a = pd * pd + pq * pq;
        let b = 2.0 * prius.rs_ohm * te / (1.5 * p_pairs);
        let disc = (b * b - 4.0 * a * qc).max(0.0);
        let wm = ((-b + disc.sqrt()) / (2.0 * a)) / p_pairs;
        if wm <= settings.speed_max_rpm * 2.0 * PI / 60.0 {
            p_peak_analytic = p_peak_analytic.max(te * wm);
        }
    }
    assert!(
        (rep_650.peak_power_w - p_peak_analytic).abs() / p_peak_analytic < 0.03,
        "ORNL Prius FW peak power: got {:.2} kW, analytic {:.2} kW",
        rep_650.peak_power_w * 1e-3,
        p_peak_analytic * 1e-3
    );
    assert!(
        rep_650.peak_efficiency > 0.93 && rep_650.peak_efficiency < 0.985,
        "peak efficiency = {:.4}",
        rep_650.peak_efficiency
    );
    assert!(
        rep_650.n_mtpa > 0 && rep_650.n_fw > 0 && rep_650.n_mtpv > 0,
        "expected MTPA ({}) + FW ({}) + MTPV ({}) regimes",
        rep_650.n_mtpa,
        rep_650.n_fw,
        rep_650.n_mtpv
    );

    // 2. 800 V SiC variant raises base speed according to the exact voltage-limit ratio (~800/650 = 1.23x)
    let (ipm800, lim_800) = ipm_800v_sic_drive_preset();
    let v_max_800 = lim_800.v_max();
    let qc_800 = prius.rs_ohm.powi(2) * i_max * i_max - v_max_800 * v_max_800;
    let rpm_base_800_analytic =
        (((-qb + (qb * qb - 4.0 * qa * qc_800).sqrt()) / (2.0 * qa)) / p_pairs) * 60.0 / (2.0 * PI);
    let rep_800 = compute_template_eff_map(ipm800.to_pmsm_spec(), lim_800, &settings)
        .expect("800 V SiC eff map");
    assert!(
        (rep_800.base_speed_rpm - rpm_base_800_analytic).abs() / rpm_base_800_analytic < 0.02,
        "800 V SiC base speed: got {:.1} rpm, analytic {:.1} rpm",
        rep_800.base_speed_rpm,
        rpm_base_800_analytic
    );

    // 3. SynRM multi-layer flux barriers template
    let synrm = synrm_3barrier_preset();
    let synrm_regs = synrm.build_regions_2d();
    assert!(synrm_regs.iter().any(|r| r.name == "rotor_core"));
    assert!(synrm.saliency_ratio() > 5.0);
    assert!(synrm.mtpa_torque_nm(50.0) > 40.0);

    // 4. EESM wound rotor + damper bars template
    let eesm = eesm_automotive_preset();
    let eesm_regs = eesm.build_regions_2d();
    assert!(eesm_regs.iter().any(|r| r.name == "field_go"));
    assert!(eesm_regs.iter().any(|r| r.name == "field_ret"));
    assert!(eesm_regs.iter().any(|r| r.name == "damper_bars"));
    let (psi0, pf0) = eesm.field_flux_and_loss(0.0);
    let (psi_nom, pf_nom) = eesm.field_flux_and_loss(eesm.i_field_nom_a);
    assert_eq!(psi0, 0.0);
    assert_eq!(pf0, 0.0);
    assert!(psi_nom > 0.05 && pf_nom > 50.0);

    // 5. SRM 12/8 doubly-slotted template
    let srm = srm_12_8_preset();
    let srm_regs = srm.build_regions_2d();
    assert_eq!(srm_regs.len(), 4);
    let (la, ta) = srm.phase_inductance_and_torque(0.0, 20.0);
    let (lu, tu) = srm.phase_inductance_and_torque(PI / srm.n_rotor_poles as f64, 20.0);
    let (_, t_mid) = srm.phase_inductance_and_torque(-0.5 * PI / srm.n_rotor_poles as f64, 40.0);
    assert!(la > lu * 4.0, "aligned inductance ({la}) must far exceed unaligned ({lu})");
    assert!(ta.abs() < 1e-12 && tu.abs() < 1e-12, "torque must vanish at aligned/unaligned positions");
    assert!(t_mid > 0.0, "positive motoring torque when dL/dtheta > 0, got {t_mid}");
}
