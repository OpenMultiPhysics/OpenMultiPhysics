//! Validation test for `echem_p2d_cell` (Newman P2D & SPMe Li-ion cell component).
//!
//! Reference: Doyle, Fuller & Newman (1993), *J. Electrochem. Soc.* 140(6); Marquis et al. (2019).
//! Verifies zero validation issues, exact 1C current-density scaling, solid lithium conservation
//! (< 1e-10 relative error), monotonic discharge voltage & SOC drop, positive overpotential and
//! heat generation, and NMC vs LFP nominal voltage ordering.

use crate::support::{channel, curve, metric, single_comp_project};
use omp::electrochem::comps::{P2D_CELL, P2D_CHEMISTRIES, P2D_MODELS, defs, run_standalone, validate};
use omp::electrochem::p2d::LiIonCellParams;
use omp::model::Value;

#[test]
fn echem_p2d_cell_nmc_and_spme_lfp() {
    let comp_defs = defs();

    // 1. Default P2D Graphite/NMC 1C discharge
    let p_nmc = single_comp_project(
        &comp_defs,
        P2D_CELL,
        "CellNMC",
        &[("duration", Value::Num(600.0)), ("dt", Value::Num(30.0))],
    );
    let mut issues = Vec::new();
    validate(&p_nmc, &mut issues);
    assert!(issues.is_empty(), "expected 0 validation issues, got {issues:?}");

    let r_nmc = run_standalone(&p_nmc, 0).expect("P2D NMC run");
    let v_ch = channel(&r_nmc, "CellNMC", "voltage");
    let soc_ch = channel(&r_nmc, "CellNMC", "SOC");
    let q_ch = channel(&r_nmc, "CellNMC", "heat generation");
    let eta_ch = channel(&r_nmc, "CellNMC", "overpotential");
    assert_eq!(v_ch.len(), 20);
    assert!(curve(&r_nmc, "CellNMC", "voltage").y.len() == 20);
    assert!(curve(&r_nmc, "CellNMC", "SOC").y.len() == 20);
    assert!(curve(&r_nmc, "CellNMC", "heat generation").y.len() == 20);
    assert!(curve(&r_nmc, "CellNMC", "overpotential").y.len() == 20);

    // Exact 1C current density reference
    let ref_i_1c = 0.80 * LiIonCellParams::nmc_graphite().theoretical_anode_c_m2() / 3600.0;
    let i_app = metric(&r_nmc, "CellNMC", "applied current density");
    assert!((i_app - ref_i_1c).abs() / ref_i_1c < 1e-12, "applied 1C current density {i_app} != {ref_i_1c}");

    // Exact solid lithium conservation across spherical particles
    let li_err = metric(&r_nmc, "CellNMC", "solid lithium balance error");
    assert!(li_err < 1e-10, "solid lithium balance error too large: {li_err:.3e}");

    // Monotonic discharge voltage & SOC drop, positive overpotential and heat
    let v_init = metric(&r_nmc, "CellNMC", "initial voltage");
    let v_final = metric(&r_nmc, "CellNMC", "final voltage");
    assert!(v_init > 3.5 && v_init < 4.3, "unexpected NMC initial voltage {v_init}");
    assert!(v_final < v_init, "discharge voltage must fall: {v_init} -> {v_final}");
    assert!(soc_ch.last().unwrap() < soc_ch.first().unwrap(), "SOC must fall during discharge");
    assert!(eta_ch.iter().all(|&e| e > 0.0), "discharge overpotential must be positive");
    assert!(q_ch.iter().all(|&q| q.is_finite()), "heat generation must be finite");
    assert!(metric(&r_nmc, "CellNMC", "mean heat generation") > 0.0);

    // 2. SPMe Graphite/LFP 0.5C discharge
    let p_lfp = single_comp_project(
        &comp_defs,
        P2D_CELL,
        "CellLFP",
        &[
            ("model", Value::Choice(P2D_MODELS[1].into())),
            ("chemistry", Value::Choice(P2D_CHEMISTRIES[1].into())),
            ("c_rate", Value::Num(0.5)),
            ("duration", Value::Num(600.0)),
            ("dt", Value::Num(30.0)),
        ],
    );
    let mut issues_lfp = Vec::new();
    validate(&p_lfp, &mut issues_lfp);
    assert!(issues_lfp.is_empty(), "expected 0 issues for SPMe LFP, got {issues_lfp:?}");

    let r_lfp = run_standalone(&p_lfp, 0).expect("SPMe LFP run");
    let v_lfp = metric(&r_lfp, "CellLFP", "initial voltage");
    assert!(v_lfp > 3.0 && v_lfp < 3.55, "unexpected LFP plateau voltage {v_lfp}");
    assert!(v_lfp < v_init, "LFP voltage ({v_lfp}) must be lower than NMC ({v_init})");

    // 3. Invalid C-rate fails validation
    let p_bad = single_comp_project(&comp_defs, P2D_CELL, "BadCell", &[("c_rate", Value::Num(-1.0))]);
    let mut bad_issues = Vec::new();
    validate(&p_bad, &mut bad_issues);
    assert!(bad_issues.iter().any(|i| i.error), "negative C-rate must produce validation error");
}


// Merged from circuit/echem_p2d_faraday_conservation.rs
mod merged_echem_p2d_faraday_conservation {
    // Newman P2D & SPMe Li-ion battery verification: Faraday lithium mass conservation across
    // anode, cathode, and electrolyte, and C-rate discharge voltage response.

    use omp::electrochem::{FARADAY, LiIonCellParams, P2dBatterySolver, SpmeBatterySolver};

    #[test]
    fn p2d_and_spme_faraday_conservation_and_discharge() {
        let params = LiIonCellParams::nmc_graphite();
        let mut p2d = P2dBatterySolver::new(params.clone());
        let i_app = 20.0; // A/m^2
        let dt = 10.0;
        let n_steps = 60; // 600 s

        let init = p2d.step(0.0, dt).expect("zero-current init");
        let q_solid_0 = init.solid_li_mol_m2;
        let q_elec_0 = init.electrolyte_li_mol_m2;
        let th_n_0 = init.theta_n_mean;
        let th_p_0 = init.theta_p_mean;

        let res = p2d.discharge_constant_current(i_app, dt, n_steps, 2.5).expect("P2D discharge");
        let last = res.steps.last().unwrap();

        // Total solid Li and total electrolyte Li must each remain invariant
        let solid_err = (last.solid_li_mol_m2 - q_solid_0).abs() / q_solid_0;
        let elec_err = (last.electrolyte_li_mol_m2 - q_elec_0).abs() / q_elec_0;
        assert!(solid_err < 1e-8, "solid lithium inventory drift {solid_err:.3e}");
        assert!(elec_err < 1e-8, "electrolyte lithium inventory drift {elec_err:.3e}");

        // Anode Li loss == Cathode Li gain == I * t / F
        let cap_n = params.eps_s_n * params.l_n * params.cs_max_n;
        let cap_p = params.eps_s_p * params.l_p * params.cs_max_p;
        let dq_an = (th_n_0 - last.theta_n_mean) * cap_n;
        let dq_ca = (last.theta_p_mean - th_p_0) * cap_p;
        let dq_faraday = i_app * (n_steps as f64 * dt) / FARADAY;
        assert!((dq_an - dq_faraday).abs() / dq_faraday < 1e-7, "anode Faraday dQ {dq_an:.6} vs I*t/F {dq_faraday:.6}");
        assert!((dq_ca - dq_faraday).abs() / dq_faraday < 1e-7, "cathode Faraday dQ {dq_ca:.6} vs I*t/F {dq_faraday:.6}");
        assert!(
            last.voltage_v < res.steps[0].voltage_v && last.voltage_v > 3.0,
            "NMC discharge voltage curve invalid: V0={}, Vend={}",
            res.steps[0].voltage_v,
            last.voltage_v
        );

        // SPMe comparison against P2D at moderate rate
        let mut spme = SpmeBatterySolver::new(params);
        let mut spme_v = 0.0;
        for _ in 0..n_steps {
            spme_v = spme.step(i_app, dt).voltage_v;
        }
        assert!((spme_v - last.voltage_v).abs() < 0.05, "SPMe V={spme_v:.4} V diverged from P2D V={:.4} V", last.voltage_v);
    }
}
