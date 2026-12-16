//! Validation test for `echem_dac_sorbent` (Thermal-Swing Direct Air Capture packed bed component).
//!
//! References: Toth (1971); Glueckauf (1955) LDF mass transfer.
//! Verifies zero validation issues, exact discrete CO2 mass conservation (< 1e-10 relative error),
//! exact analytical Langmuir equilibrium loading, positive CO2 desorption, and finite positive
//! specific thermal energy (GJ/tCO2).

use crate::support::{channel, curve, metric, single_comp_project};
use omp::electrochem::comps::{DAC_ISOTHERMS, DAC_SORBENT, defs, run_standalone, validate};
use omp::electrochem::dac::SorbentMaterial;
use omp::model::Value;

#[test]
fn echem_dac_sorbent_toth_and_langmuir_tsa() {
    let comp_defs = defs();

    // 1. Default Toth amine-silica TSA cycle
    let p_toth = single_comp_project(&comp_defs, DAC_SORBENT, "DacToth", &[]);
    let mut issues = Vec::new();
    validate(&p_toth, &mut issues);
    assert!(issues.is_empty(), "expected 0 validation issues, got {issues:?}");

    let r_toth = run_standalone(&p_toth, 0).expect("DAC Toth TSA run");
    let q_ch = channel(&r_toth, "DacToth", "CO2 loading");
    let t_ch = channel(&r_toth, "DacToth", "bed temperature");
    assert_eq!(q_ch.len(), 120);
    assert_eq!(t_ch.len(), 120);
    assert_eq!(curve(&r_toth, "DacToth", "CO2 loading").y.len(), 120);
    assert_eq!(curve(&r_toth, "DacToth", "bed temperature").y.len(), 120);
    assert!(curve(&r_toth, "DacToth", "adsorption isotherm (T_ads)").x.len() > 10);

    let mass_err = metric(&r_toth, "DacToth", "mass balance relative error");
    assert!(mass_err < 1e-10, "DAC CO2 discrete mass balance error {mass_err:.3e} >= 1e-10");

    let m_des = metric(&r_toth, "DacToth", "CO2 desorbed");
    let ste = metric(&r_toth, "DacToth", "specific thermal energy");
    assert!(m_des > 0.0, "must desorb positive CO2 mass, got {m_des}");
    assert!(ste > 0.0 && ste.is_finite(), "specific thermal energy must be positive & finite, got {ste}");
    assert!(
        *t_ch.last().unwrap() > 350.0,
        "bed must heat toward desorption temperature 373 K, got {}",
        t_ch.last().unwrap()
    );

    // 2. Langmuir isotherm: verify exact closed-form equilibrium loading at feed p_CO2
    let p_lang = single_comp_project(
        &comp_defs,
        DAC_SORBENT,
        "DacLangmuir",
        &[("isotherm", Value::Choice(DAC_ISOTHERMS[1].into()))],
    );
    let mut issues_l = Vec::new();
    validate(&p_lang, &mut issues_l);
    assert!(issues_l.is_empty(), "Langmuir DAC validation issues: {issues_l:?}");

    let r_lang = run_standalone(&p_lang, 0).expect("DAC Langmuir TSA run");
    let mat = SorbentMaterial::amine_silica();
    let p_co2 = 420.0e-6 * 101_325.0;
    let b_ref = mat.b0_1_pa; // T_ads == T_ref == 298.15 K
    let q_exact = mat.q_max_mol_kg * (b_ref * p_co2) / (1.0 + b_ref * p_co2);
    let q_reported = metric(&r_lang, "DacLangmuir", "equilibrium loading at feed");
    assert!((q_reported - q_exact).abs() / q_exact < 1e-12, "Langmuir equilibrium loading {q_reported} != {q_exact}");
    assert!(metric(&r_lang, "DacLangmuir", "mass balance relative error") < 1e-10);
}
