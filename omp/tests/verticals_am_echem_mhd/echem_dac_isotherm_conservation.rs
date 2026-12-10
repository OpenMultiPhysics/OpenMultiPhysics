//! DAC sorbent bed validation: Langmuir/Toth temperature-dependent equilibrium isotherms
//! and discrete $\text{CO}_2$ mass conservation across a full TSA adsorption–desorption cycle.

use omp::electrochem::{DacBedConfig, DacColumnSolver, IsothermModel, SorbentMaterial};

#[test]
fn dac_isotherm_and_tsa_mass_conservation() {
    let mut sorb_l = SorbentMaterial::amine_silica();
    sorb_l.isotherm = IsothermModel::Langmuir;
    let p_co2 = 40.53; // 400 ppm at 1 atm [Pa]
    let q_cold = sorb_l.equilibrium_loading(p_co2, 298.15);
    let q_hot = sorb_l.equilibrium_loading(p_co2, 373.15);
    let b_cold = sorb_l.affinity(298.15);
    let q_langmuir_exact = sorb_l.q_max_mol_kg * b_cold * p_co2 / (1.0 + b_cold * p_co2);
    assert!(
        (q_cold - q_langmuir_exact).abs() < 1e-12,
        "Langmuir loading {q_cold} vs exact {q_langmuir_exact}"
    );
    assert!(
        q_cold > 5.0 * q_hot,
        "Exothermic sorbent affinity must drop sharply on heating: cold={q_cold:.3}, hot={q_hot:.3}"
    );

    let mut col = DacColumnSolver::new(SorbentMaterial::amine_silica(), DacBedConfig::default(), 298.15);
    let cyc = col.run_tsa_cycle(1800.0, 900.0, 1.0, 0.40, 0.05, 400.0e-6, 298.15, 373.15);
    assert!(
        cyc.mass_balance_rel_err < 1e-9,
        "TSA CO2 discrete mass balance residual {:.3e} exceeds 1e-9",
        cyc.mass_balance_rel_err
    );
    assert!(cyc.co2_desorbed_mol > 1.0, "expected >1 mol CO2 desorbed, got {}", cyc.co2_desorbed_mol);
    assert!(
        cyc.specific_thermal_energy_gj_per_tco2 > 2.0 && cyc.specific_thermal_energy_gj_per_tco2 < 40.0,
        "TSA specific thermal energy {} GJ/tCO2 out of expected physical range",
        cyc.specific_thermal_energy_gj_per_tco2
    );
}
