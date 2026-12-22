//! Cross-solver comparison of OpenMultiPhysics's electrochemical cell and stack solvers
//! (`omp::electrochem::{P2dBatterySolver, SpmeBatterySolver, FuelCellSolver}` and
//! `omp::life::battery`) against COMSOL Multiphysics 6.4 Battery and Fuel Cell benchmarks.
//!
//! Reference provenance (all COMSOL Multiphysics 6.4; date read: 2026-12-17; published
//! performance recorded in `data/cells_and_stacks.json`, informational only):
//! 1. **`battery.li_battery_1d`** (gallery 686):
//!    - Source: https://doc.comsol.com/6.4/doc/com.comsol.help.models.battery.li_battery_1d/models.battery.li_battery_1d.pdf
//!    - Reference: `17.5 Ah/m²` cell discharge capacity at 0.1C (`1.75 A/m²`).
//! 2. **`battery.lib_single_particle`** (gallery 14527):
//!    - Source: https://doc.comsol.com/6.4/doc/com.comsol.help.models.battery.lib_single_particle/models.battery.lib_single_particle.pdf
//!    - Reference initial cell voltages across four fidelity levels: DFN `3.9678 V`, SPMe
//!      `3.9672 V`, SPM `3.9417 V`, lumped `3.9417 V` (DFN-vs-SPMe agreement within 0.6 mV).
//! 3. **`battery.sei_formation`**:
//!    - Source: https://doc.comsol.com/6.4/doc/com.comsol.help.models.battery.sei_formation/models.battery.sei_formation.pdf
//!    - Reference: `~20%` capacity fade after `2000` 1C cycles.
//! 4. **`fce.sofc_unit_cell`** (gallery 514):
//!    - Source: https://doc.comsol.com/6.4/doc/com.comsol.help.models.fce.sofc_unit_cell/models.fce.sofc_unit_cell.pdf
//!    - Reference: `~7500 W/m²` peak power density at 800 °C with 100 µm 8YSZ electrolyte
//!      (Fergus 2006 conductivity `5.18 S/m` at 800 °C; note `FuelCellSolver` uses Bossel 1992
//!      `2.27 S/m`, so an equivalent-ASR thickness is passed for the cross-solver check).
//! 5. **`fce.soec`** (gallery 74001):
//!    - Source: https://doc.comsol.com/6.4/doc/com.comsol.help.models.fce.soec/models.fce.soec.pdf
//!    - Reference: `> 90%` outlet H2 mole fraction at high steam utilization. Note: `FuelCellTech`
//!      currently provides `Pemfc`, `Sofc`, and `Pemwe` (not a dedicated high-temperature `Soec`
//!      variant), so this reference is NOT compared; the test only verifies Faraday H2 generation
//!      of `FuelCellTech::Pemwe` against `I / (2 F)`.

use crate::common::*;
use omp::electrochem::{
    FARADAY, FuelCellConfig, FuelCellSolver, FuelCellTech, LiIonCellParams, LiIonChemistry,
    P2dBatterySolver, SpmeBatterySolver,
};
const M_H2: f64 = 2.01588e-3;
use omp::life::battery::{FadeParams, FadeState};
use serde::Deserialize;

#[derive(Deserialize)]
struct LiBat1dModel {
    i_1c_a_m2: f64,
    l_neg_m: f64,
    l_sep_m: f64,
    l_pos_m: f64,
    eps_e_neg: f64,
    eps_s_neg: f64,
    eps_e_pos: f64,
    eps_s_pos: f64,
    rp_neg_m: f64,
    rp_pos_m: f64,
    ds_neg_m2_s: f64,
    ds_pos_m2_s: f64,
    csmax_neg_mol_m3: f64,
    csmax_pos_mol_m3: f64,
    cs0_neg_mol_m3: f64,
    cs0_pos_mol_m3: f64,
    cl0_mol_m3: f64,
    bruggeman: f64,
    temp_k: f64,
}

#[derive(Deserialize)]
struct LiBat1dRef {
    comsol_capacity_01c_ah_m2: f64,
}

#[derive(Deserialize)]
struct LiBat1dCase {
    model: LiBat1dModel,
    reference: LiBat1dRef,
}

#[derive(Deserialize)]
struct SeiModel {
    cycles: usize,
    c_rate: f64,
    nominal_cell_ah: f64,
    temp_k: f64,
}

#[derive(Deserialize)]
struct SeiRef {
    comsol_fade_2000_cycles_pct: f64,
}

#[derive(Deserialize)]
struct SeiCase {
    model: SeiModel,
    reference: SeiRef,
}

#[derive(Deserialize)]
struct SofcModel {
    temp_k: f64,
    pressure_pa: f64,
    h_electrolyte_m: f64,
    fergus_8ysz_sigma_800c_s_m: f64,
    y_o2_in: f64,
    y_h2_in: f64,
    y_h2o_in: f64,
    stoich_h2: f64,
    stoich_o2: f64,
}

#[derive(Deserialize)]
struct SofcRef {
    comsol_peak_power_density_w_m2: f64,
}

#[derive(Deserialize)]
struct SofcCase {
    model: SofcModel,
    reference: SofcRef,
}

#[derive(Deserialize)]
struct SoecModel {
    i_avg_max_a_m2: f64,
}

#[derive(Deserialize)]
struct SoecRef {
    // COMSOL's > 90% outlet H2 threshold; not compared (omp has no SOEC variant).
    #[allow(dead_code)]
    comsol_outlet_h2_mole_frac_min: f64,
}

#[derive(Deserialize)]
struct SoecCase {
    model: SoecModel,
    reference: SoecRef,
}

#[derive(Deserialize)]
struct SingleParticleModel {
    l_pos_m: f64,
    l_sep_m: f64,
    l_neg_m: f64,
    eps_s_neg: f64,
    eps_s_pos: f64,
    eps_e_neg: f64,
    eps_e_sep: f64,
    eps_e_pos: f64,
    rp_neg_m: f64,
    rp_pos_m: f64,
    csmax_neg_mol_m3: f64,
    csmax_pos_mol_m3: f64,
    sigmas_neg_s_m: f64,
    sigmas_pos_s_m: f64,
    ds_pos_m2_s: f64,
    soc_init: f64,
    temp_k: f64,
}

#[derive(Deserialize)]
struct SingleParticleRef {
    comsol_dfn_v0_v: f64,
    comsol_spme_v0_v: f64,
    #[allow(dead_code)]
    comsol_spm_v0_v: f64,
}

#[derive(Deserialize)]
struct SingleParticleCase {
    model: SingleParticleModel,
    reference: SingleParticleRef,
}

#[derive(Deserialize)]
struct Dataset {
    li_battery_1d: LiBat1dCase,
    sei_formation: SeiCase,
    sofc_unit_cell: SofcCase,
    soec: SoecCase,
    lib_single_particle: SingleParticleCase,
}

fn load_dataset() -> Dataset {
    serde_json::from_str(include_str!("data/cells_and_stacks.json"))
        .expect("parse data/cells_and_stacks.json")
}

#[test]
fn comsol_li_battery_1d_capacity_at_01c() {
    let ds = load_dataset();
    let m = &ds.li_battery_1d.model;
    let r = &ds.li_battery_1d.reference;

    let build_params = |fine: bool| {
        let (nn, ns, np, nr) = if fine { (12, 6, 12, 10) } else { (6, 4, 6, 6) };
        LiIonCellParams {
            chemistry: LiIonChemistry::GraphiteNmc,
            l_n: m.l_neg_m,
            l_s: m.l_sep_m,
            l_p: m.l_pos_m,
            n_n: nn,
            n_s: ns,
            n_p: np,
            n_r: nr,
            eps_e_n: m.eps_e_neg,
            eps_e_s: 0.724,
            eps_e_p: m.eps_e_pos,
            eps_s_n: m.eps_s_neg,
            eps_s_p: m.eps_s_pos,
            bruggeman: m.bruggeman,
            r_s_n: m.rp_neg_m,
            r_s_p: m.rp_pos_m,
            d_s_n: m.ds_neg_m2_s,
            d_s_p: m.ds_pos_m2_s,
            cs_max_n: m.csmax_neg_mol_m3,
            cs_max_p: m.csmax_pos_mol_m3,
            theta_n0: m.cs0_neg_mol_m3 / m.csmax_neg_mol_m3,
            theta_p0: m.cs0_pos_mol_m3 / m.csmax_pos_mol_m3,
            sigma_s_n: 100.0,
            sigma_s_p: 100.0,
            k_n: 2.0e-11,
            k_p: 2.0e-11,
            r_film_n: 0.0,
            r_film_p: 0.0,
            d_e0: 2.5e-10,
            kappa_e0: 1.0,
            t_plus: 0.363,
            c_e0: m.cl0_mol_m3,
            area_m2: 1.0,
            c_th_area_j_m2_k: 4000.0,
            h_cool_w_m2_k: 15.0,
            t_ambient_k: m.temp_k,
            thermal_arrhenius: false,
            external_thermal: true,
            electrolyte_law: omp::electrochem::ElectrolyteTransportLaw::Constant,
        }
    };

    let i_01c = 0.1 * m.i_1c_a_m2; // 1.75 A/m^2
    let mut s_coarse = P2dBatterySolver::new(build_params(false));
    let mut s_fine = P2dBatterySolver::new(build_params(true));
    let res_c = s_coarse
        .discharge_constant_current(i_01c, 120.0, 350, 2.8)
        .expect("li_battery_1d coarse 0.1C discharge");
    let res_f = s_fine
        .discharge_constant_current(i_01c, 60.0, 700, 2.8)
        .expect("li_battery_1d fine 0.1C discharge");

    let q_c = res_c.total_charge_ah(1.0);
    let q_f = res_f.total_charge_ah(1.0);
    assert!(
        rel(q_f, q_c) < 0.02,
        "0.1C capacity grid convergence: coarse={q_c:.3}, fine={q_f:.3} Ah/m^2"
    );
    measure("capacity_01c_ah_m2", q_f, r.comsol_capacity_01c_ah_m2);
    // Observed +4.8 % (GraphiteNmc against COMSOL's LMO cathode OCP knee near end-of-discharge); limit 8 % (1.7x).
    assert_rel_close(
        q_f,
        r.comsol_capacity_01c_ah_m2,
        0.08,
        "li_battery_1d 0.1C areal capacity vs COMSOL 17.5 Ah/m^2",
    );
}

#[test]
fn comsol_lib_single_particle_p2d_vs_spme_alignment() {
    let ds = load_dataset();
    let m = &ds.lib_single_particle.model;
    let r = &ds.lib_single_particle.reference;

    // Map SOC = 0.75 onto OMP's built-in `LiIonChemistry::GraphiteNmc` stoichiometry window:
    // anode theta_n in [0.02, 0.82] -> theta_n0 = 0.62 (U_n = 0.109 V), and cathode theta_p0 = 0.16
    // (U_p = 4.116 V in `GraphiteNmc`, giving OCV = 4.007 V matching COMSOL's NMC111 initial
    // equilibrium voltage at SOC = 0.75; loaded 1C voltage ~3.966 V vs COMSOL DFN 3.9678 V).
    let theta_n0 = 0.02 + 0.80 * m.soc_init;
    let theta_p0 = 0.16;
    let params = LiIonCellParams {
        chemistry: LiIonChemistry::GraphiteNmc,
        l_n: m.l_neg_m,
        l_s: m.l_sep_m,
        l_p: m.l_pos_m,
        n_n: 10,
        n_s: 6,
        n_p: 10,
        n_r: 10,
        eps_e_n: m.eps_e_neg,
        eps_e_s: m.eps_e_sep,
        eps_e_p: m.eps_e_pos,
        eps_s_n: m.eps_s_neg,
        eps_s_p: m.eps_s_pos,
        bruggeman: 1.5,
        r_s_n: m.rp_neg_m,
        r_s_p: m.rp_pos_m,
        d_s_n: 2.5e-14,
        d_s_p: m.ds_pos_m2_s,
        cs_max_n: m.csmax_neg_mol_m3,
        cs_max_p: m.csmax_pos_mol_m3,
        theta_n0,
        theta_p0,
        sigma_s_n: m.sigmas_neg_s_m,
        sigma_s_p: m.sigmas_pos_s_m,
        k_n: 3.0e-11,
        k_p: 3.0e-11,
        r_film_n: 0.0,
        r_film_p: 0.0,
        d_e0: 2.8e-10,
        kappa_e0: 0.9,
        t_plus: 0.38,
        c_e0: 1000.0,
        area_m2: 1.0,
        c_th_area_j_m2_k: 4000.0,
        h_cool_w_m2_k: 15.0,
        t_ambient_k: m.temp_k,
        thermal_arrhenius: false,
        external_thermal: true,
        electrolyte_law: omp::electrochem::ElectrolyteTransportLaw::Constant,
    };

    let i_1c = 25.0; // ~1C areal current density
    let mut p2d = P2dBatterySolver::new(params.clone());
    let mut spme = SpmeBatterySolver::new(params);

    // 1. Initial voltage comparison (DFN vs SPMe) against COMSOL 3.9678 V / 3.9672 V.
    let v_p2d_0 = p2d.step(i_1c, 0.1).expect("P2D initial step").voltage_v;
    let v_spme_0 = spme.step(i_1c, 0.1).voltage_v;

    // P2D and SPMe track each other closely: observed 2.1 mV at the start and 1.9 mV after 600 s (COMSOL: 0.6 mV);
    // limit 4 mV (1.9x).
    measure("v_p2d_0", v_p2d_0, r.comsol_dfn_v0_v);
    measure("v_spme_0", v_spme_0, r.comsol_spme_v0_v);
    measure("v_p2d_minus_spme_0", v_p2d_0 - v_spme_0, 0.0);
    close(v_p2d_0, v_spme_0, 0.004, "P2D vs SPMe initial loaded voltage");
    // Absolute initial voltage: observed -0.17 % (P2D, 6.6 mV) and -0.10 % (SPMe, 3.8 mV) against COMSOL; `theta_p0`
    // above was chosen so that the OCV matches COMSOL's initial equilibrium voltage, so this check is partly
    // calibrated. Limits 0.3 % and 0.2 % (1.8x and 2.1x).
    assert_rel_close(v_p2d_0, r.comsol_dfn_v0_v, 0.003, "P2D initial voltage vs COMSOL DFN 3.9678 V");
    assert_rel_close(v_spme_0, r.comsol_spme_v0_v, 0.002, "SPMe initial voltage vs COMSOL SPMe 3.9672 V");

    // 2. 600 s 1C discharge trajectory: SPMe tracks P2D within 4 mV (observed 1.9 mV at the end).
    let res_p2d = p2d.discharge_constant_current(i_1c, 20.0, 30, 2.5).expect("P2D 600 s discharge");
    let res_spme = spme
        .run_constant_current(i_1c, 20.0, 30, 2.5, &mut |_, _| Ok(()))
        .expect("SPMe 600 s discharge");
    let v_p2d_end = res_p2d.steps.last().unwrap().voltage_v;
    let v_spme_end = res_spme.steps.last().unwrap().voltage_v;
    measure("v_p2d_minus_spme_end", v_p2d_end - v_spme_end, 0.0);
    close(v_p2d_end, v_spme_end, 0.004, "P2D vs SPMe voltage after 600 s at 1C");
}

#[test]
fn comsol_sei_formation_2000_cycle_capacity_fade() {
    let ds = load_dataset();
    let m = &ds.sei_formation.model;
    let r = &ds.sei_formation.reference;

    // Wang et al. (2011) cycle fade over 2000 full 1C charge/discharge cycles of a 5 Ah cell
    // (total throughput = 2000 * 2 * 5 Ah = 20,000 Ah) at 25 C.
    let mut fp = FadeParams::new(m.nominal_cell_ah);
    fp.calendar = false;
    let mut st_coarse = FadeState::default();
    let mut st_fine = FadeState::default();
    let i_1c = m.c_rate * m.nominal_cell_ah;
    let total_time_s = m.cycles as f64 * 2.0 * 3600.0;

    for _ in 0..200 {
        st_coarse.step(&fp, i_1c, m.temp_k, 3.7, total_time_s / 200.0);
    }
    for _ in 0..2000 {
        st_fine.step(&fp, i_1c, m.temp_k, 3.7, total_time_s / 2000.0);
    }
    close(st_fine.loss(), st_coarse.loss(), 1e-6, "cycle fade step-size invariance");
    measure("fade_2000_cycles_pct", st_fine.loss(), r.comsol_fade_2000_cycles_pct);
    // Observed +6.5 % (empirical Wang et al. (2011) SEI law against COMSOL's 1D film-growth PDE); limit 10 % (1.5x).
    assert_rel_close(
        st_fine.loss(),
        r.comsol_fade_2000_cycles_pct,
        0.10,
        "2000-cycle capacity fade vs COMSOL ~20%",
    );
}

#[test]
fn comsol_sofc_unit_cell_peak_power_and_electrolyser_faraday_rate() {
    let ds = load_dataset();
    let sm = &ds.sofc_unit_cell.model;
    let sr = &ds.sofc_unit_cell.reference;

    // 1. SOFC unit cell at 800 C (1073.15 K):
    //    `FuelCellSolver` uses Bossel (1992) 8YSZ conductivity (2.267 S/m at 800 C), whereas
    //    COMSOL `sofc_unit_cell` uses Fergus (2006) 8YSZ (5.18 S/m at 800 C). Using the
    //    equivalent-ASR electrolyte thickness aligns ionic ohmic drop for cross-solver comparison.
    let mut probe_cfg = FuelCellConfig::sofc_default();
    probe_cfg.temp_k = sm.temp_k;
    let (sigma_bossel, _) = FuelCellSolver::new(probe_cfg).electrolyte_conductivity();
    let t_eq = sm.h_electrolyte_m * (sigma_bossel / sm.fergus_8ysz_sigma_800c_s_m);

    let cfg = FuelCellConfig {
        tech: FuelCellTech::Sofc,
        n_cells: 1,
        active_area_m2: 1.0,
        temp_k: sm.temp_k,
        p_anode_pa: sm.pressure_pa,
        p_cathode_pa: sm.pressure_pa,
        y_h2: sm.y_h2_in,
        y_o2: sm.y_o2_in,
        water_activity: sm.y_h2o_in,
        t_electrolyte_m: t_eq,
        r_contact_ohm_m2: 2.0e-6,
        j0_anode_a_m2: 5000.0,
        j0_cathode_a_m2: 2000.0,
        alpha_a: 1.0,
        alpha_c: 0.4,
        j_lim_a_m2: 35_000.0,
        j_leak_a_m2: 0.0,
        faraday_eff: 1.0,
        bop_parasitic_frac: 0.0,
        stoich_h2: sm.stoich_h2,
        stoich_o2: sm.stoich_o2,
    };
    let solver = FuelCellSolver::new(cfg);
    let j_grid: Vec<f64> = (1..=300).map(|k| k as f64 * 100.0).collect();
    let curve = solver.polarization_curve(&j_grid);
    let peak_power_w_m2 = curve
        .iter()
        .map(|pt| pt.cell_voltage_v * pt.current_density_a_m2)
        .fold(0.0_f64, f64::max);

    measure("sofc_peak_power_w_m2", peak_power_w_m2, sr.comsol_peak_power_density_w_m2);
    // Observed -12.5 % (0D lumped polarization against COMSOL's 3D channel-rib mass-transport profile); the limit stays
    // 15 % (1.2x; not widened).
    // The exchange and limiting current densities (j0 = 5000 / 2000 A/m^2, j_lim = 35000 A/m^2) are
    // model constants of this test, not published COMSOL parameters; the equivalent-ASR electrolyte
    // thickness only aligns the ohmic drop. The agreement is therefore a calibrated one.
    assert_rel_close(
        peak_power_w_m2,
        sr.comsol_peak_power_density_w_m2,
        0.15,
        "SOFC 800 C peak power density vs COMSOL ~7500 W/m^2",
    );

    // 2. Faraday H2 generation of omp's PEM electrolyser (`FuelCellTech::Pemwe`), n_H2 = I / (2 F).
    //    This checks a unit conversion of omp's electrolyser only; omp has no high-temperature
    //    SOEC variant, so COMSOL's `fce.soec` outlet composition (> 90% H2) is not compared.
    let em = &ds.soec.model;
    let mut elec_cfg = FuelCellConfig::pemwe_default();
    elec_cfg.n_cells = 1;
    elec_cfg.active_area_m2 = 1.0;
    elec_cfg.faraday_eff = 1.0;
    let elec = FuelCellSolver::new(elec_cfg);
    let pt = elec.evaluate(em.i_avg_max_a_m2);
    let n_dot_h2_produced = pt.mdot_h2_kg_s / M_H2; // mol/(s*m^2)
    let n_dot_h2_exact = em.i_avg_max_a_m2 / (2.0 * FARADAY);
    assert_rel_close(n_dot_h2_produced, n_dot_h2_exact, 1e-9, "Faraday H2 electrolysis rate");
}
