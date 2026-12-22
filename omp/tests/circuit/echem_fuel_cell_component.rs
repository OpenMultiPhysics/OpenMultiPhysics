//! Validation test for `echem_fuel_cell` (PEMFC, SOFC, and PEMWE electrochemical stack component).
//!
//! References: Springer et al. (1991); Carmo et al. (2013); O'Hayre et al. (2016).
//! Verifies zero validation issues, exact Nernst reversible potential, exact Springer Nafion
//! proton conductivity, exact Faraday stoichiometric H2 mass flow, and polarization monotonicity.

use crate::support::{curve, metric, single_comp_project};
use omp::electrochem::FARADAY;
use omp::electrochem::comps::{FC_TECHS, FUEL_CELL, defs, run_standalone, validate};
use omp::electrochem::fuel_cell::{FuelCellConfig, FuelCellSolver, springer_lambda, springer_sigma_s_m};
use omp::model::Value;

#[test]
fn echem_fuel_cell_pemfc_sofc_and_pemwe() {
    let comp_defs = defs();

    // 1. PEMFC with 1D channel depletion enabled
    let p_pem = single_comp_project(&comp_defs, FUEL_CELL, "PemStack", &[("run_1d_channel", Value::Bool(true))]);
    let mut issues = Vec::new();
    validate(&p_pem, &mut issues);
    assert!(issues.is_empty(), "expected 0 validation issues, got {issues:?}");

    let r_pem = run_standalone(&p_pem, 0).expect("PEMFC run");
    let v_curve = curve(&r_pem, "PemStack", "cell voltage");
    let p_curve = curve(&r_pem, "PemStack", "power density");
    let h2_curve = curve(&r_pem, "PemStack", "H2 flow");
    let eff_curve = curve(&r_pem, "PemStack", "stack efficiency");
    assert_eq!(v_curve.x.len(), 31);
    assert_eq!(p_curve.y.len(), 31);
    assert_eq!(h2_curve.y.len(), 31);
    assert_eq!(eff_curve.y.len(), 31);
    assert_eq!(curve(&r_pem, "PemStack", "1D local current density").x.len(), 12);

    // Exact Nernst potential & Springer conductivity match closed-form correlations
    let ref_solver = FuelCellSolver::new(FuelCellConfig::pemfc_default());
    let e_nernst_ref = ref_solver.nernst_voltage();
    let e_nernst = metric(&r_pem, "PemStack", "Nernst reversible voltage");
    assert!((e_nernst - e_nernst_ref).abs() < 1e-12, "PEMFC Nernst {e_nernst} != {e_nernst_ref}");
    let sigma_ref = springer_sigma_s_m(springer_lambda(1.0), 353.15);
    let sigma = metric(&r_pem, "PemStack", "electrolyte conductivity");
    assert!((sigma - sigma_ref).abs() / sigma_ref < 1e-12, "Springer sigma {sigma} != {sigma_ref}");
    // Closed form of Springer, Zawodzinski & Gottesfeld (1991) written out here: lambda(a = 1) = 0.043 + 17.81 -
    // 39.85 + 36.0 = 14.003 and sigma = (0.005139 lambda - 0.00326) exp(1268 (1/303 - 1/T)) S/cm at T = 353.15 K,
    // i.e. 0.124468 S/cm = 12.4468 S/m.
    let lambda_1 = 0.043 + 17.81 - 39.85 + 36.0;
    let sigma_springer = (0.005_139 * lambda_1 - 0.003_26) * (1268.0_f64 * (1.0 / 303.0 - 1.0 / 353.15)).exp() * 100.0;
    assert!((sigma_springer - 12.446_768).abs() < 1e-5, "closed-form Springer sigma {sigma_springer} S/m");
    assert!(
        (sigma - sigma_springer).abs() / sigma_springer < 1e-9,
        "component sigma {sigma} vs Springer {sigma_springer}"
    );

    // Exact Faraday H2 mass flow at mid-sweep current density (7550 A/m^2)
    let j_mid = 0.5 * (100.0 + 15_000.0);
    let m_h2_exact = 100.0 * (j_mid * 0.03) * 2.015_88e-3 / (2.0 * FARADAY);
    let m_h2 = metric(&r_pem, "PemStack", "rated H2 flow");
    assert!((m_h2 - m_h2_exact).abs() / m_h2_exact < 1e-12, "Faraday H2 flow {m_h2} != {m_h2_exact}");

    // Polarization curve strictly decreasing with j for fuel cell
    for w in v_curve.y.windows(2) {
        assert!(w[1] < w[0], "PEMFC voltage must decrease with current density: {} -> {}", w[0], w[1]);
    }
    assert!(metric(&r_pem, "PemStack", "peak power density") > 3000.0);

    // 2. PEMWE electrolyzer (voltage must increase with j and exceed Nernst)
    let p_we = single_comp_project(
        &comp_defs,
        FUEL_CELL,
        "PemweStack",
        &[
            ("tech", Value::Choice(FC_TECHS[2].into())),
            ("temp", Value::Num(343.15)),
            ("p_anode", Value::Num(150_000.0)),
            ("p_cathode", Value::Num(3_000_000.0)),
            ("j_lim", Value::Num(35_000.0)),
        ],
    );
    let mut issues_we = Vec::new();
    validate(&p_we, &mut issues_we);
    assert!(issues_we.is_empty(), "PEMWE validation issues: {issues_we:?}");
    let r_we = run_standalone(&p_we, 0).expect("PEMWE run");
    let v_we = curve(&r_we, "PemweStack", "cell voltage");
    for w in v_we.y.windows(2) {
        assert!(w[1] > w[0], "PEMWE voltage must increase with current density: {} -> {}", w[0], w[1]);
    }
    let e_we = metric(&r_we, "PemweStack", "Nernst reversible voltage");
    assert!(v_we.y[0] > e_we, "PEMWE cell voltage {} must exceed Nernst {}", v_we.y[0], e_we);
    assert!(metric(&r_we, "PemweStack", "specific energy") > 35.0);

    // 3. SOFC at 1023.15 K
    let p_sofc = single_comp_project(
        &comp_defs,
        FUEL_CELL,
        "SofcStack",
        &[
            ("tech", Value::Choice(FC_TECHS[1].into())),
            ("temp", Value::Num(1023.15)),
            ("water_activity", Value::Num(0.15)),
            ("j_lim", Value::Num(25_000.0)),
        ],
    );
    let mut issues_sofc = Vec::new();
    validate(&p_sofc, &mut issues_sofc);
    assert!(issues_sofc.is_empty(), "SOFC validation issues: {issues_sofc:?}");
    let r_sofc = run_standalone(&p_sofc, 0).expect("SOFC run");
    let e_sofc = metric(&r_sofc, "SofcStack", "Nernst reversible voltage");
    assert!(e_sofc > 0.90 && e_sofc < 1.15, "SOFC Nernst voltage out of range: {e_sofc}");
}


// Merged from circuit/echem_pemfc_pemwe_nernst.rs
mod merged_echem_pemfc_pemwe_nernst {
    // PEMFC, SOFC, and PEMWE verification: Nernst reversible voltage, Springer (1991) Nafion
    // conductivity, Faraday $\text{H}_2$ rate, and 1D along-channel current distribution.

    use omp::electrochem::{
        FARADAY, FuelCellChannel1d, FuelCellConfig, FuelCellSolver, R_GAS, springer_lambda, springer_sigma_s_m,
    };

    #[test]
    fn pemfc_pemwe_sofc_nernst_springer_and_faraday() {
        let pem = FuelCellConfig::pemfc_default();
        let solver = FuelCellSolver::new(pem.clone());
        let e_rev = solver.nernst_voltage();
        let t = pem.temp_k;
        let p_h2 = pem.p_anode_pa * pem.y_h2 / 101_325.0;
        let p_o2 = pem.p_cathode_pa * pem.y_o2 / 101_325.0;
        let e_exact = (1.229 - 0.85e-3 * (t - 298.15))
            + (R_GAS * t / (2.0 * FARADAY)) * (p_h2 * p_o2.sqrt() / pem.water_activity).ln();
        assert!((e_rev - e_exact).abs() < 1e-9, "PEMFC Nernst {e_rev:.6} V vs analytic {e_exact:.6} V");

        // Springer (1991) membrane hydration check at a_w = 1.0 -> lambda = 14.003
        let lam = springer_lambda(1.0);
        assert!((lam - 14.003).abs() < 1e-3, "Springer lambda(1.0) = {lam:.4}");
        let sig = springer_sigma_s_m(lam, 353.15);
        assert!(sig > 10.0 && sig < 18.0, "Springer Nafion conductivity at 80 C: {sig:.2} S/m");

        // PEMWE Faraday H2 rate & thermoneutral heat switch (checked against input current density j)
        let we_cfg = FuelCellConfig::pemwe_default();
        let we = FuelCellSolver::new(we_cfg.clone());
        let pt_low = we.evaluate(500.0);
        let j_high = 15_000.0;
        let pt_high = we.evaluate(j_high);
        assert!(pt_low.cell_voltage_v > we.nernst_voltage());
        let i_expected = j_high * we_cfg.active_area_m2;
        assert!(
            (pt_high.stack_current_a - i_expected).abs() / i_expected < 1e-12,
            "PEMWE stack current {} A vs j*A {} A",
            pt_high.stack_current_a,
            i_expected
        );
        let h2_expected =
            we_cfg.faraday_eff * j_high * we_cfg.active_area_m2 * we_cfg.n_cells as f64 * 2.015_88e-3 / (2.0 * FARADAY);
        assert!(
            (pt_high.mdot_h2_kg_s - h2_expected).abs() / h2_expected < 1e-9,
            "PEMWE Faraday H2 rate {} vs {}",
            pt_high.mdot_h2_kg_s,
            h2_expected
        );

        // SOFC operating point and 1D PEMFC along-channel depletion
        let sofc = FuelCellSolver::new(FuelCellConfig::sofc_default());
        let s_pt = sofc.evaluate(5000.0);
        assert!(s_pt.cell_voltage_v > 0.65 && s_pt.cell_voltage_v < 1.05);

        let ch1d = FuelCellChannel1d::new(pem, 10);
        let ch_res = ch1d.solve_at_mean_current(8000.0);
        assert!((ch_res.mean_j_a_m2 - 8000.0).abs() < 20.0);
        assert!(
            ch_res.local_j_a_m2[0] > ch_res.local_j_a_m2[9],
            "reactant depletion along channel must lower downstream current density"
        );
    }
}
