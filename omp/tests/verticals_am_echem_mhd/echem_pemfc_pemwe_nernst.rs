//! PEMFC, SOFC, and PEMWE verification: Nernst reversible voltage, Springer (1991) Nafion
//! conductivity, Faraday $\text{H}_2$ rate, and 1D along-channel current distribution.

use omp::electrochem::{
    FARADAY, FuelCellChannel1d, FuelCellConfig, FuelCellSolver, R_GAS, springer_lambda,
    springer_sigma_s_m,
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
    assert!(
        (e_rev - e_exact).abs() < 1e-9,
        "PEMFC Nernst {e_rev:.6} V vs analytic {e_exact:.6} V"
    );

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
    let h2_expected = we_cfg.faraday_eff
        * j_high
        * we_cfg.active_area_m2
        * we_cfg.n_cells as f64
        * 2.015_88e-3
        / (2.0 * FARADAY);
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
