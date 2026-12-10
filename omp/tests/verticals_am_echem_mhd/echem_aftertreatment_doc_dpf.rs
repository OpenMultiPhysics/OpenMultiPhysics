//! Aftertreatment validation: DOC Voltz (1973) light-off S-curve and Wall-Flow DPF
//! Konstandopoulos–Johnson (1989) Darcy wall + soot-cake pressure drop.

use omp::electrochem::{
    CatalystBrick, CatalystKind, DocKinetics, DpfConfig, ExhaustGas, MonolithGeometry, R_GAS,
    ScrKinetics, WallFlowDpf,
};

#[test]
fn doc_light_off_scr_reduction_and_dpf_darcy_cake() {
    let geom = MonolithGeometry::default();
    let doc_cold = CatalystBrick::new(geom.clone(), CatalystKind::Doc(DocKinetics::default()), 20, 380.0);
    let doc_hot = CatalystBrick::new(geom.clone(), CatalystKind::Doc(DocKinetics::default()), 20, 680.0);

    let mut g_cold = ExhaustGas::default();
    g_cold.temp_k = 380.0;
    let mut d1 = doc_cold;
    let r_cold = d1.step(g_cold, 0.1);

    let mut g_hot = ExhaustGas::default();
    g_hot.temp_k = 680.0;
    let mut d2 = doc_hot;
    let r_hot = d2.step(g_hot, 0.1);

    assert!(
        r_cold.conversion_co < 0.05 && r_hot.conversion_co > 0.90,
        "DOC light-off curve failed: CO conv at 380 K = {:.3}, at 680 K = {:.3}",
        r_cold.conversion_co,
        r_hot.conversion_co
    );

    // NH3-SCR standard + fast SCR check at 550 K
    let mut scr = CatalystBrick::new(geom, CatalystKind::Scr(ScrKinetics::default()), 16, 550.0);
    let mut g_scr = ExhaustGas::default();
    g_scr.temp_k = 550.0;
    g_scr.y_nh3 = 4.5e-4;
    g_scr.y_no = 2.25e-4;
    g_scr.y_no2 = 2.25e-4;
    let mut r_scr = scr.step(g_scr, 0.5);
    for _ in 0..20 {
        r_scr = scr.step(g_scr, 0.5);
    }
    assert!(
        r_scr.conversion_nox > 0.50,
        "Fast NH3-SCR conversion expected > 50%, got {:.3}",
        r_scr.conversion_nox
    );

    // Wall-flow DPF Darcy wall + soot-cake pressure drop check
    let dpf_cfg = DpfConfig::default();
    let a_filt = WallFlowDpf::new(dpf_cfg.clone(), 0.0, 600.0).filtration_area();
    let target_cake_thickness = 1.0e-4; // 0.1 mm
    let m_soot = target_cake_thickness * dpf_cfg.soot_cake_density_kg_m3 * a_filt;
    let mut dpf = WallFlowDpf::new(dpf_cfg.clone(), m_soot, 600.0);
    let mut g_dpf = ExhaustGas::default();
    g_dpf.temp_k = 600.0;
    g_dpf.soot_conc_kg_m3 = 0.0;
    let r_dpf = dpf.step(g_dpf, 0.01);

    let mu_g = g_dpf.viscosity();
    let vw = r_dpf.wall_velocity_m_s;
    let dp_wall_exact = mu_g * vw * dpf_cfg.wall_thickness_m / dpf_cfg.wall_permeability_m2;
    let dp_cake_exact = mu_g * vw * target_cake_thickness / dpf_cfg.soot_cake_permeability_m2;
    assert!(
        (r_dpf.dp_wall_pa - dp_wall_exact).abs() / dp_wall_exact < 1e-6,
        "DPF wall dP {} vs Darcy {}",
        r_dpf.dp_wall_pa,
        dp_wall_exact
    );
    assert!(
        (r_dpf.dp_cake_pa - dp_cake_exact).abs() / dp_cake_exact < 1e-6,
        "DPF cake dP {} vs Darcy {}",
        r_dpf.dp_cake_pa,
        dp_cake_exact
    );
}

#[test]
fn doc_first_order_pfr_analytical_conversion() {
    // Isothermal trace-CO plug-flow benchmark with zero inhibition and thin washcoat (eta -> 1)
    // comparing spatial marching (`CatalystBrick::step` 4-substep per cell) against 1 - exp(-k_eff * tau).
    let mut geom = MonolithGeometry::default();
    geom.washcoat_thickness_m = 1.0e-9; // Thiele modulus < 1e-3 -> effectiveness factor = 1.0
    let mut kin = DocKinetics::default();
    kin.k_inh_co_0 = 0.0;
    kin.k_inh_hc_0 = 0.0;
    kin.a_hc = 0.0;
    kin.a_no = 0.0;

    let t_iso = 475.0;
    let mut gas = ExhaustGas::default();
    gas.temp_k = t_iso;
    gas.mass_flow_kg_s = 0.05;
    gas.y_co = 1.0e-4;
    gas.y_hc = 0.0;
    gas.y_no = 0.0;
    gas.y_no2 = 0.0;
    gas.y_o2 = 0.10;

    let c_tot = gas.total_molar_conc();
    let rho_g = gas.density();
    let u_int = gas.mass_flow_kg_s / (rho_g * geom.frontal_area_m2 * geom.void_fraction);
    let residence = geom.length_m / u_int;
    let d_ab = 2.0e-5 * (t_iso / 300.0).powf(1.75);
    let k_mass = 3.0 * d_ab / geom.hydraulic_diam_m;
    let k_co = kin.a_co * (-kin.ea_co / (R_GAS * t_iso)).exp() / t_iso;
    let k_kin = geom.gsa_m2_m3 * k_co * gas.y_o2 / c_tot;
    let k_mt = geom.gsa_m2_m3 * k_mass;
    let k_eff = (k_kin * k_mt) / (k_kin + k_mt);
    let conv_exact = 1.0 - (-k_eff * residence).exp();

    let mut doc_coarse = CatalystBrick::new(geom.clone(), CatalystKind::Doc(kin.clone()), 10, t_iso);
    let mut doc_fine = CatalystBrick::new(geom, CatalystKind::Doc(kin), 40, t_iso);
    let r_coarse = doc_coarse.step(gas, 1.0e-4);
    let r_fine = doc_fine.step(gas, 1.0e-4);

    let err_coarse = (r_coarse.conversion_co - conv_exact).abs() / conv_exact;
    let err_fine = (r_fine.conversion_co - conv_exact).abs() / conv_exact;
    assert!(
        err_coarse < 0.01,
        "10-cell 4-substep PFR CO conversion {:.6} vs exact {:.6} (rel err {:.4})",
        r_coarse.conversion_co,
        conv_exact,
        err_coarse
    );
    assert!(
        err_fine < 0.003 && err_fine < 0.35 * err_coarse,
        "40-cell PFR refinement failed: err_fine={err_fine:.5}, err_coarse={err_coarse:.5}"
    );
}
