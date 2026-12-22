//! DAC sorbent bed validation: Langmuir/Toth temperature-dependent equilibrium isotherms, discrete $\text{CO}_2$ mass
//! conservation across a full TSA adsorption-desorption cycle, and the conservation laws the packed-bed column has to
//! obey step by step.
//!
//! References: Toth (1971) isotherm, Glueckauf (1955) linear driving force kinetics, and the energy and mass balances of
//! the cell-wise implicit bed discretization.
//!
//! * Isotherms: Langmuir $q = q_m b p / (1 + b p)$ and Toth $q = q_m b p / (1 + (b p)^t)^{1/t}$ with the sorbent
//!   constants of `SorbentMaterial::amine_silica` ($q_m = 3.2$ mol/kg, $b_0 = 1.2\times10^{-3}$ 1/Pa, $t_0 = 0.45$ at
//!   298.15 K, van 't Hoff $\Delta H = -62$ kJ/mol). At the feed partial pressure $p = 400\times10^{-6} \cdot 101325 =
//!   40.53$ Pa and 298.15 K: $b p = 0.048636$, $q_{Toth} = 0.0936973$ mol/kg (evaluated by hand).
//! * Energy balance of the bed per step: the cell equations telescope over the axial cells, so for the mean bed
//!   temperature $C_{bed} V \Delta\bar T / \Delta t = u \rho c_p A (T_{in} - T_{out}) + \dot Q_{ads} + \dot Q_{jacket}$,
//!   with $C_{bed} = (1-\varepsilon)\rho_p c_{p,s} + \varepsilon \rho c_{p,g}$ and $\dot Q_{ads} = -\Delta H\,\rho_b V\,
//!   \Delta\bar q / \Delta t$ (heat released is the molar enthalpy times the uptake). Both hold to rounding.
//! * Jacket energy bracket for the desorption phase: with the bed and the purge gas never hotter than the jacket, the
//!   jacket supplies $E = C_{bed} V (\bar T_{end} - \bar T_{start}) + |\Delta H| n_{des} - E_{gas}$, where the purge gas
//!   gives $0 \le E_{gas} \le u_p \rho c_p A (T_{des} - T_{ads}) t_{des}$. Hence
//!   $E \le C_{bed} V (T_{des} - \bar T_{start}) + |\Delta H| n_{des}$ and the matching lower bound.

use crate::common::measure;
use omp::electrochem::{DacBedConfig, DacColumnSolver, IsothermModel, SorbentMaterial};

const R_GAS: f64 = 8.314_462_618;
const M_CO2: f64 = 0.044_009_5; // kg/mol

#[test]
fn dac_isotherm_and_tsa_mass_conservation() {
    let mut sorb_l = SorbentMaterial::amine_silica();
    sorb_l.isotherm = IsothermModel::Langmuir;
    let p_co2 = 40.53; // 400 ppm at 1 atm [Pa]
    let q_cold = sorb_l.equilibrium_loading(p_co2, 298.15);
    let q_hot = sorb_l.equilibrium_loading(p_co2, 373.15);
    let b_cold = sorb_l.affinity(298.15);
    let q_langmuir_exact = sorb_l.q_max_mol_kg * b_cold * p_co2 / (1.0 + b_cold * p_co2);
    assert!((q_cold - q_langmuir_exact).abs() < 1e-12, "Langmuir loading {q_cold} vs exact {q_langmuir_exact}");
    assert!(
        q_cold > 5.0 * q_hot,
        "Exothermic sorbent affinity must drop sharply on heating: cold={q_cold:.3}, hot={q_hot:.3}"
    );
    // van 't Hoff: b(373.15 K) = b0 exp(-dH/R (1/373.15 - 1/298.15)) = b0 exp(-62000/8.314463 (1/373.15 - 1/298.15))
    let b_hot_exact = 1.2e-3 * (-(-62_000.0) / R_GAS * (1.0 / 373.15 - 1.0 / 298.15)).exp();
    assert!(
        (sorb_l.affinity(373.15) - b_hot_exact).abs() < 1e-9 * b_hot_exact,
        "affinity at 373.15 K {} vs van 't Hoff {b_hot_exact}",
        sorb_l.affinity(373.15)
    );
    // Toth loading at 298.15 K (exponent t = t0 = 0.45), hand-evaluated: 0.0936973 mol/kg.
    let q_toth = SorbentMaterial::amine_silica().equilibrium_loading(p_co2, 298.15);
    assert!((q_toth - 0.0936973).abs() < 1e-7, "Toth loading {q_toth} vs hand value 0.0936973 mol/kg");

    let mut col = DacColumnSolver::new(SorbentMaterial::amine_silica(), DacBedConfig::default(), 298.15);
    let cyc = col.run_tsa_cycle(1800.0, 900.0, 1.0, 0.40, 0.05, 400.0e-6, 298.15, 373.15);
    assert!(
        cyc.mass_balance_rel_err < 1e-9,
        "TSA CO2 discrete mass balance residual {:.3e} exceeds 1e-9",
        cyc.mass_balance_rel_err
    );
    // Fed amount in closed form: c_feed u A t = y P / (R T) * 0.40 m/s * 1 m2 * 1800 s = 11.7717 mol.
    let c_feed = 400.0e-6 * 101_325.0 / (R_GAS * 298.15);
    let fed = c_feed * 0.40 * 1.0 * 1800.0;
    assert!((cyc.co2_fed_mol - fed).abs() < 1e-9 * fed, "CO2 fed {} mol vs closed form {fed}", cyc.co2_fed_mol);
    // The sorbent cannot hold more than the equilibrium loading at the feed pressure and the coldest bed temperature
    // (the bed starts at 298.15 K and only warms), so the desorbed amount is bounded by the bed inventory at capacity
    // (101.5 kg x 0.0936973 mol/kg = 9.511 mol) plus the gas in the voids, and by the fed amount.
    let rho_b = 0.58 * 700.0;
    let capacity = rho_b * 0.25 * 1.0 * q_toth;
    let gas_voids = 0.42 * 0.25 * c_feed;
    measure("desorbed_over_capacity_mol", cyc.co2_desorbed_mol, capacity);
    assert!(
        cyc.co2_desorbed_mol <= (capacity + gas_voids).min(cyc.co2_fed_mol) * (1.0 + 1e-9),
        "desorbed {} mol above the capacity bound {} mol / fed {} mol",
        cyc.co2_desorbed_mol,
        capacity + gas_voids,
        cyc.co2_fed_mol
    );
    // The 1800 s feed of 11.77 mol exceeds the 9.51 mol capacity, so the bed is used up to near the capacity: it
    // reaches 96 % of the equilibrium loading and the 900 s purge removes 88 % of that, 0.84 of the capacity (7.99
    // mol observed), so at least 0.7 of the capacity must come off.
    assert!(
        cyc.co2_desorbed_mol > 0.7 * capacity,
        "expected > 0.7 x capacity = {} mol CO2 desorbed, got {}",
        0.7 * capacity,
        cyc.co2_desorbed_mol
    );
    measure("ste_gj_per_tco2", cyc.specific_thermal_energy_gj_per_tco2, f64::NAN);
}

#[test]
fn dac_tsa_step_energy_and_inventory_balances() {
    let sorb = SorbentMaterial::amine_silica();
    let cfg = DacBedConfig::default();
    let (t_ads_k, t_des_k, y, dt) = (298.15, 373.15, 400.0e-6, 1.0);
    let (u_ads, u_purge, n_ads, n_des) = (0.40, 0.05, 1800usize, 900usize);
    let vol = cfg.length_m * cfg.area_m2;
    let rho_b = (1.0 - cfg.bed_voidage) * sorb.rho_particle_kg_m3;
    let c_bed = rho_b * sorb.cp_solid_j_kg_k + cfg.bed_voidage * cfg.rho_gas_cp_j_m3_k;
    let dh = -sorb.dh_ads_j_mol; // 62 kJ/mol released on adsorption

    let mut col = DacColumnSolver::new(sorb.clone(), cfg.clone(), t_ads_k);
    let (mut mt_old, mut mq_old) = (t_ads_k, 0.0);
    let (mut worst_energy, mut worst_ads) = (0.0_f64, 0.0_f64);
    let (mut mt_end_ads, mut mq_end_ads) = (t_ads_k, 0.0);
    let (mut e_jacket_des, mut des_out_mol) = (0.0, 0.0);
    let (mut e_gas_des, mut e_ads_des, mut gas_end_ads_mol) = (0.0, 0.0, 0.0);
    let mean_void_gas_mol =
        |col: &DacColumnSolver| cfg.bed_voidage * vol * col.c_co2.iter().sum::<f64>() / col.c_co2.len() as f64;
    for k in 0..(n_ads + n_des) {
        let ads = k < n_ads;
        let (u, y_in, t_in) = if ads { (u_ads, y, t_ads_k) } else { (u_purge, 0.0, t_des_k) };
        let res = col.step(u, y_in, t_in, t_in, dt);
        // Energy balance of the bed (the cell equations telescope over the axial cells).
        let lhs = c_bed * vol * (res.mean_temp_k - mt_old) / dt;
        let gas = u * cfg.rho_gas_cp_j_m3_k * cfg.area_m2 * (t_in - res.t_out_k);
        let rhs = gas + res.ads_heat_released_w + res.jacket_heat_in_w;
        let scale =
            lhs.abs().max(gas.abs()).max(res.ads_heat_released_w.abs()).max(res.jacket_heat_in_w.abs()).max(1.0);
        worst_energy = worst_energy.max((lhs - rhs).abs() / scale);
        // Heat of adsorption equals the molar enthalpy times the uptake of the solid.
        let q_heat = dh * rho_b * vol * (res.mean_loading_mol_kg - mq_old) / dt;
        let scale_q = q_heat.abs().max(res.ads_heat_released_w.abs()).max(1e-6);
        worst_ads = worst_ads.max((res.ads_heat_released_w - q_heat).abs() / scale_q);
        mt_old = res.mean_temp_k;
        mq_old = res.mean_loading_mol_kg;
        if k + 1 == n_ads {
            mt_end_ads = res.mean_temp_k;
            mq_end_ads = res.mean_loading_mol_kg;
            gas_end_ads_mol = mean_void_gas_mol(&col);
        }
        if !ads {
            e_jacket_des += res.jacket_heat_in_w.max(0.0) * dt;
            des_out_mol += u * cfg.area_m2 * res.c_out_mol_m3 * dt;
            e_gas_des += gas * dt;
            e_ads_des += res.ads_heat_released_w * dt;
        }
    }
    measure("bed_energy_balance_worst_rel", worst_energy, 0.0);
    measure("heat_of_adsorption_worst_rel", worst_ads, 0.0);
    assert!(worst_energy < 1e-9, "bed energy balance residual {worst_energy:.3e} of the step terms");
    assert!(worst_ads < 1e-9, "heat of adsorption differs from enthalpy x uptake by {worst_ads:.3e}");

    // Inventory: the cell balances telescope, so over the purge (no CO2 in) what leaves equals the loss of the solid
    // inventory plus the loss of the gas held in the voids, which is the difference between the void gas at the end of
    // the adsorption (at most the feed concentration in every cell) and at the end of the purge (the bed is still
    // desorbing then, so the voids hold more than at the start, 0.0039 mol against 0.0016 mol).
    let (mq_end, mt_end) = (mq_old, mt_old);
    let n_solid_des = rho_b * vol * (mq_end_ads - mq_end);
    let c_feed = y * cfg.pressure_pa / (R_GAS * t_ads_k);
    let gas_voids = cfg.bed_voidage * vol * c_feed;
    let gas_end_mol = mean_void_gas_mol(&col);
    measure("desorbed_minus_solid_inventory_mol", des_out_mol - n_solid_des, gas_end_ads_mol - gas_end_mol);
    assert!(
        gas_end_ads_mol <= gas_voids * (1.0 + 1e-9),
        "void gas {gas_end_ads_mol} mol above the feed value {gas_voids}"
    );
    // exact identity; the 1e-9 mol band is the Newton tolerance of the cell solve (1e-12 mol/m3/s) over 900 steps
    assert!(
        (des_out_mol - n_solid_des - (gas_end_ads_mol - gas_end_mol)).abs() < 1e-9,
        "purge outflow {des_out_mol} mol vs solid inventory lost {n_solid_des} mol plus void gas lost {} mol",
        gas_end_ads_mol - gas_end_mol
    );
    // The bed holds no more than the equilibrium capacity at the feed pressure and the coldest temperature.
    let capacity = rho_b * vol * sorb.equilibrium_loading(y * cfg.pressure_pa, t_ads_k);
    assert!(
        rho_b * vol * mq_end_ads <= capacity * (1.0 + 1e-9),
        "adsorbed inventory {} mol above the equilibrium capacity {capacity} mol",
        rho_b * vol * mq_end_ads
    );
    // Linear driving force decay in 900 steps of 1 s: even with a vanishing equilibrium loading the solid keeps the
    // fraction (1 + k dt)^-900 = 1.5e-6 of its loading (the decay floor), so the residual cannot be lower. The purge
    // is not that complete: the 0.05 m/s sweep carries the CO2 away slowly and the jacket warms the bed only to 363 K
    // after 900 s (time constant C_bed / (h a) = 560 s), where the equilibrium loading is still above zero. The
    // residual of 0.120 observed (an independent replication of the cell equations gives the same) is bounded by
    // 0.25: most of the loading has left.
    let residual = mq_end / mq_end_ads;
    let floor = (1.0 + sorb.k_ldf_1_s * dt).powi(-(n_des as i32));
    measure("residual_solid_fraction", residual, floor);
    assert!(residual > floor && residual < 0.25, "residual solid loading fraction {residual:.3e} after the purge");

    // Jacket energy bracket (see the header).
    let dh_n = dh * n_solid_des;
    let e_up = c_bed * vol * (t_des_k - mt_end_ads) + dh_n;
    let e_gas_max = u_purge * cfg.rho_gas_cp_j_m3_k * cfg.area_m2 * (t_des_k - t_ads_k) * n_des as f64 * dt;
    let e_lo = c_bed * vol * (mt_end - mt_end_ads) + dh_n - e_gas_max;
    measure("jacket_energy_over_upper_bound", e_jacket_des, e_up);
    // Exact energy balance of the purge from the step identities (bed enthalpy, purge gas and heat of desorption):
    // the sum of the per-step balances, observed to 3e-14.
    let e_exact = c_bed * vol * (mt_end - mt_end_ads) - e_gas_des - e_ads_des;
    measure("jacket_energy_vs_summed_balance", e_jacket_des, e_exact);
    assert!(
        (e_jacket_des - e_exact).abs() < 1e-8 * e_exact.abs(),
        "desorption jacket energy {e_jacket_des} J vs summed step balance {e_exact} J"
    );
    assert!(
        e_jacket_des <= e_up * (1.0 + 1e-9) && e_jacket_des >= e_lo,
        "desorption jacket energy {e_jacket_des} J outside [{e_lo}, {e_up}] J"
    );

    // The reported specific energy is the jacket energy per tonne of desorbed CO2, in GJ/t (unit conversion).
    let mut col2 = DacColumnSolver::new(sorb, cfg, t_ads_k);
    let cyc = col2.run_tsa_cycle(n_ads as f64 * dt, n_des as f64 * dt, dt, u_ads, u_purge, y, t_ads_k, t_des_k);
    let ste = e_jacket_des / 1.0e9 / (des_out_mol * M_CO2 / 1000.0);
    measure("ste_vs_independent_integration", cyc.specific_thermal_energy_gj_per_tco2, ste);
    assert!(
        (cyc.specific_thermal_energy_gj_per_tco2 - ste).abs() < 1e-9 * ste,
        "specific thermal energy {} GJ/tCO2 vs {ste} from the jacket energy and desorbed mass",
        cyc.specific_thermal_energy_gj_per_tco2
    );
}


// Merged from thermal/echem_dac_sorbent_component.rs
mod merged_echem_dac_sorbent_component {
    // Validation test for `echem_dac_sorbent` (Thermal-Swing Direct Air Capture packed bed component).
    //
    // References: Toth (1971); Glueckauf (1955) LDF mass transfer.
    // Verifies zero validation issues, exact discrete CO2 mass conservation (< 1e-10 relative error),
    // exact analytical Langmuir and Toth equilibrium loadings at the feed, and for the default 600 s + 600 s Toth cycle
    // (0.25 m^3 bed, 406 kg/m^3 bulk density, feed 420 ppm at 0.25 m/s):
    // * the captured fraction equals desorbed moles over the fed moles c u A t = 0.0171671 mol/m^3 x 0.25 m/s x 1 m^2 x
    //   600 s = 2.5751 mol,
    // * the desorbed moles equal the solid inventory lost, 406 kg/m^3 x 0.25 m^3 x (q_end_ads - q_end), plus the loss of
    //   the CO2 held in the voids, which is the void gas at the end of the adsorption (at most 0.42 x 0.25 m^3 x
    //   0.0171671 mol/m^3 = 1.8e-3 mol) minus the void gas at the end of the purge (the bed is still desorbing then:
    //   7.5e-3 mol). The gas profile is not a channel of the component, so the same cycle is replayed with the column
    //   solver the component wraps (defaults of the component) and the identity is checked to 1e-9 mol,
    // * the specific thermal energy (GJ/tCO2 x desorbed tonnes) lies between the bounds from the bed energy balance:
    //   upper C V (T_des - T_end_ads) + |dH| n_solid, lower C V (T_end - T_end_ads) + |dH| n_solid - u_p rho c_p A (T_des
    //   - T_ads) t_des (the purge gas can only add heat), with C = 447085 J/(m^3 K) and |dH| = 62 kJ/mol.

    use crate::common::measure;
    use crate::support::{channel, curve, metric, single_comp_project};
    use omp::electrochem::comps::{DAC_ISOTHERMS, DAC_SORBENT, defs, run_standalone, validate};
    use omp::electrochem::dac::{DacBedConfig, DacColumnSolver, SorbentMaterial};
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
        // Lumped relaxation of the bed toward 373.15 K with the jacket and purge gas, tau = C / (h a + u rho c_p / L) =
        // 447085 / (800 + 231) = 434 s: 373.15 - 75 exp(-600/434) = 354.3 K (the endothermic desorption delays it).
        measure("bed_end_temperature_k", *t_ch.last().unwrap(), 354.3);
        // observed 0.68 K above the lumped estimate (0.2 %): the estimate takes the purge gas as leaving at the mean bed
        // temperature and ignores the heat of desorption (up to 1.4 K lower) and the axial lag of the sweep, so 1.5 K
        assert!(
            (*t_ch.last().unwrap() - 354.3).abs() < 1.5,
            "bed end temperature {} K vs the lumped relaxation estimate 354.3 K",
            t_ch.last().unwrap()
        );
        assert!(
            *t_ch.last().unwrap() > 350.0,
            "bed must heat toward desorption temperature 373 K, got {}",
            t_ch.last().unwrap()
        );
        assert!(*t_ch.last().unwrap() <= 373.15 + 1e-9, "bed hotter than the jacket: {}", t_ch.last().unwrap());

        // Toth equilibrium loading at the 420 ppm feed (p = 42.5565 Pa, b p = 0.0510678, t = 0.45), hand value.
        let q_feed = metric(&r_toth, "DacToth", "equilibrium loading at feed");
        assert!((q_feed - 0.0973985).abs() < 1e-6, "Toth loading at feed {q_feed} vs hand value 0.0973985 mol/kg");
        let peak = metric(&r_toth, "DacToth", "peak CO2 loading");
        assert!(peak <= q_feed * (1.0 + 1e-9), "peak loading {peak} above the equilibrium loading at the feed {q_feed}");

        // Captured fraction, inventory and energy bracket (see the header). Loading history: 60 adsorption steps of 10 s,
        // then 60 desorption steps.
        let (rho_b, vol, c_bed, dh) = (406.0, 0.25, 447_085.4, 62_000.0);
        let c_feed = 420.0e-6 * 101_325.0 / (8.314_462_618 * 298.15);
        let fed = c_feed * 0.25 * 1.0 * 600.0;
        let des_mol = m_des / 0.044_009_5;
        let frac = metric(&r_toth, "DacToth", "CO2 captured fraction");
        measure("captured_fraction", frac, des_mol / fed);
        assert!((frac - des_mol / fed).abs() < 1e-9, "captured fraction {frac} vs desorbed/fed = {}", des_mol / fed);
        let n_solid = rho_b * vol * (q_ch[59] - q_ch[119]);
        let gas_voids = 0.42 * vol * c_feed;
        // Replay with the column solver of the component (the defaults of the component are those of `DacBedConfig`, the
        // 420 ppm feed at 0.25 m/s for 60 steps of 10 s, then the 0.05 m/s purge at 373.15 K for 60 steps).
        let mut col = DacColumnSolver::new(SorbentMaterial::amine_silica(), DacBedConfig::default(), 298.15);
        let void_gas_mol = |col: &DacColumnSolver| 0.42 * vol * col.c_co2.iter().sum::<f64>() / col.c_co2.len() as f64;
        let (mut gas_end_ads, mut des_replay_mol) = (0.0, 0.0);
        for k in 0..120 {
            if k < 60 {
                col.step(0.25, 420.0e-6, 298.15, 298.15, 10.0);
                if k == 59 {
                    gas_end_ads = void_gas_mol(&col);
                }
            } else {
                let res = col.step(0.05, 0.0, 373.15, 373.15, 10.0);
                des_replay_mol += 0.05 * 1.0 * res.c_out_mol_m3 * 10.0;
            }
        }
        let gas_lost = gas_end_ads - void_gas_mol(&col);
        measure("desorbed_minus_solid_inventory_mol", des_mol - n_solid, gas_lost);
        assert!(gas_end_ads <= gas_voids * (1.0 + 1e-9), "void gas {gas_end_ads} mol above the feed value {gas_voids}");
        assert!(
            (des_replay_mol - des_mol).abs() < 1e-9 * des_mol,
            "component desorbed {des_mol} mol vs replay with the column solver {des_replay_mol} mol"
        );
        // exact identity; the 1e-9 mol band is the Newton tolerance of the cell solve accumulated over 120 steps
        assert!(
            (des_mol - n_solid - gas_lost).abs() < 1e-9,
            "desorbed {des_mol} mol vs solid inventory lost {n_solid} mol plus void gas lost {gas_lost} mol"
        );
        let e_j = ste * 1.0e9 * (m_des / 1000.0);
        let e_up = c_bed * vol * (373.15 - t_ch[59]) + dh * n_solid;
        let e_lo = c_bed * vol * (t_ch[119] - t_ch[59]) + dh * n_solid - 0.05 * 1155.75 * 1.0 * 75.0 * 600.0;
        measure("jacket_energy_over_upper_bound", e_j, e_up);
        assert!(e_j <= e_up * (1.0 + 1e-9) && e_j >= e_lo, "jacket energy {e_j} J outside the bracket [{e_lo}, {e_up}] J");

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
}


// Merged from thermal/options_thermal.rs
mod merged_langmuir_sorbent_option {
    use crate::common::*;

    #[test]
    fn langmuir_sorbent_isotherm_gives_the_closed_form_loading_above_the_toth_loading() {
        use omp::electrochem::comps::{DAC_SORBENT, defs as dac_defs, run_standalone as dac_run};
        use omp::electrochem::dac::SorbentMaterial;
        let comp_defs = dac_defs();
        let rows = [("echem_dac_sorbent", "isotherm", "Langmuir")];
        let mat = SorbentMaterial::amine_silica();
        // equilibrium loading at the 420 ppm feed (T_ads = T_ref): Langmuir q = q_m b p / (1 + b p) (Langmuir 1918)
        let p_co2 = 420.0e-6 * 101_325.0;
        let q_exact = mat.q_max_mol_kg * (mat.b0_1_pa * p_co2) / (1.0 + mat.b0_1_pa * p_co2);
        for (kind, key, option) in rows {
            assert_eq!(kind, DAC_SORBENT);
            let p = crate::support::single_comp_project(&comp_defs, kind, "Dac", &[(key, Value::Choice(option.into()))]);
            let r = dac_run(&p, 0).expect("Langmuir TSA run");
            let q = crate::support::metric(&r, "Dac", "equilibrium loading at feed");
            measure("dac_langmuir_feed_loading", q, q_exact);
            assert!((q - q_exact).abs() < 1e-12 * q_exact, "{option}: loading at the feed {q} against {q_exact} mol/kg");
            // the default Toth isotherm (exponent 0.45 < 1) loads less at low coverage: bp = 0.051, 0.0974 against {q_exact}
            let toth = crate::support::single_comp_project(&comp_defs, kind, "Dac", &[]);
            let q_toth = crate::support::metric(&dac_run(&toth, 0).expect("Toth run"), "Dac", "equilibrium loading at feed");
            assert!(q > 1.05 * q_toth, "Langmuir {q} mol/kg against Toth {q_toth} mol/kg at the feed");
            assert!(crate::support::metric(&r, "Dac", "mass balance relative error") < 1e-10, "CO2 mass balance");
        }
    }
}
