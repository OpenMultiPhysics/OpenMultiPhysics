//! Cross-solver comparison of OpenMultiPhysics's Doyle-Fuller-Newman (P2D) lithium-ion cell
//! solver (`omp::electrochem::P2dBatterySolver`) against published COMSOL Multiphysics discharge
//! curves archived in PyBaMM (`Marquis2019` parameter set) at 0.1C, 0.5C, 1C, 2C, and 3C.
//!
//! Reference provenance:
//! - Solver: COMSOL Multiphysics (curves published in PyBaMM `pybamm-data` v1.0.2, BSD-3-Clause).
//! - Source: https://docs.pybamm.org/en/stable/source/examples/notebooks/models/compare-comsol-discharge-curve.html
//! - Dataset: https://github.com/pybamm-team/pybamm-data/releases/tag/v1.0.2 (`comsol_{01,05,1,2,3}C.json`).
//! - Parameter set: Marquis, Sulzer, Timms, Please & Chapman (2019), *J. Electrochem. Soc.*
//!   166(15), A3693-A3706 (Dualfoil 1998 Graphite MCMB 2528 / LiCoO2 + Capiglia 1999 electrolyte).
//! - Date read: 2026-12-17.
//! - Published performance: COMSOL none published; PyBaMM 0.08 s set-up + 0.03 s solve (1 h
//!   discharge, hardware not stated); DandeLiion ~1 s on web server (~10,000 equations). Recorded
//!   in `data/battery_discharge.json` (informational only; never asserted on).
//!
//! Model alignment & scope note:
//! All geometric, porosity, particle-radius, solid-diffusivity, electronic-conductivity (COMSOL
//! effective conductivity alignment: `sigma_s_n = 126 S/m`, `sigma_s_p = 16.6 S/m`), Butler-Volmer
//! exchange-rate (`k_n = 2e-5 / F`, `k_p = 6e-7 / F`), and reference electrolyte transport
//! parameters (`D_e(1000) = 2.7877e-10 m^2/s`, `kappa_e(1000) = 1.1046 S/m`, `t_+ = 0.4`) match
//! Marquis (2019) exactly. Because `omp::electrochem::p2d::LiIonChemistry` currently provides
//! `GraphiteNmc` and `GraphiteLfp` (not yet `GraphiteLco` Dualfoil OCP or concentration-dependent
//! Capiglia `D_e(c_e)` / `kappa_e(c_e)`), absolute terminal voltage `V(t)` has an OCP baseline
//! offset (~125-185 mV between NMC and LiCoO2). Therefore this test compares:
//! 1. **Instantaneous cell polarization** `eta(0+) = U_ocv(theta_0) - V(0+)` across all five
//!    C-rates (0.1C-3C), which is strictly independent of the OCP curve shape and evaluated at the
//!    exact initial concentration `c_e = 1000 mol/m^3` where `D_e(1000)` and `kappa_e(1000)` match
//!    Capiglia (1999) identically. Tolerance: max(3 mV, 3%) on the fine grid (discretization error
//!    verified by coarse-to-fine refinement).
//! 2. **Mid-discharge electrolyte concentration span** `Delta c_e = c_e(0) - c_e(L)` and **cell
//!    polarization** `eta(t_mid) = U_ocv(theta_bar) - V(t_mid)` at `t_mid = 1809 s / C_rate`:
//!    within 10% for `Delta c_e` at 0.1C-1C (where `c_e` stays near `1000 mol/m^3`), and within
//!    25% at 2C-3C where Capiglia's concentration-dependent `D_e(c_e)` softens the salt gradient.
//! 3. **Grid/time-step convergence** between coarse (`n = 8/4/8, n_r = 8`) and fine
//!    (`n = 16/8/16, n_r = 16`) discretizations, plus exact Faraday lithium conservation (`< 1e-8`).

use crate::common::cross_solver;
use omp::electrochem::{FARADAY, LiIonCellParams, LiIonChemistry, P2dBatterySolver};
use serde::Deserialize;

#[derive(Deserialize)]
struct CRateRef {
    label: String,
    c_rate: f64,
    current_a_m2: f64,
    #[allow(dead_code)]
    t_end_s: f64,
    #[allow(dead_code)]
    v_initial_v: f64,
    eta_initial_v: f64,
    t_mid_s: f64,
    #[allow(dead_code)]
    v_mid_v: f64,
    eta_mid_v: f64,
    ce_mid_anode_mol_m3: f64,
    ce_mid_cathode_mol_m3: f64,
}

#[derive(Deserialize)]
struct BatteryDataset {
    c_rates: Vec<CRateRef>,
}

fn load_dataset() -> BatteryDataset {
    cross_solver::parse_typed("battery_discharge", include_str!("data/battery_discharge.json"))
}

/// Builds `LiIonCellParams` matching the Marquis (2019) COMSOL benchmark geometry, kinetics,
/// and reference electrolyte transport at `c_e0 = 1000 mol/m^3` and `T = 298.15 K` (isothermal).
fn marquis2019_params(fine: bool) -> LiIonCellParams {
    let (nn, ns, np, nr) = if fine { (16, 8, 16, 16) } else { (8, 4, 8, 8) };
    let d_e_1000 = 5.34e-10 * (-0.65_f64).exp();
    let kappa_e_1000 = 0.0911 + 1.9101 - 1.052 + 0.1554;
    LiIonCellParams {
        chemistry: LiIonChemistry::GraphiteNmc,
        l_n: 100.0e-6,
        l_s: 25.0e-6,
        l_p: 100.0e-6,
        n_n: nn,
        n_s: ns,
        n_p: np,
        n_r: nr,
        eps_e_n: 0.30,
        eps_e_s: 1.00,
        eps_e_p: 0.30,
        eps_s_n: 0.60,
        eps_s_p: 0.50,
        bruggeman: 1.5,
        r_s_n: 10.0e-6,
        r_s_p: 10.0e-6,
        d_s_n: 3.9e-14,
        d_s_p: 1.0e-13,
        cs_max_n: 24983.2619938437,
        cs_max_p: 51217.9257309275,
        theta_n0: 0.80,
        theta_p0: 0.60,
        sigma_s_n: 126.0,
        sigma_s_p: 16.6,
        k_n: 2.0e-5 / FARADAY,
        k_p: 6.0e-7 / FARADAY,
        r_film_n: 0.0,
        r_film_p: 0.0,
        d_e0: d_e_1000,
        kappa_e0: kappa_e_1000,
        t_plus: 0.40,
        c_e0: 1000.0,
        area_m2: 1.0,
        c_th_area_j_m2_k: 4000.0,
        h_cool_w_m2_k: 15.0,
        t_ambient_k: 298.15,
        thermal_arrhenius: false,
        external_thermal: true,
        electrolyte_law: omp::electrochem::ElectrolyteTransportLaw::Constant,
    }
}

/// Evaluates `eta(0+)`, `eta(t_mid)`, `Delta c_e(t_mid)`, and Li conservation drift at one C-rate.
fn run_crate(params: &LiIonCellParams, i_app: f64, t_mid: f64, n_steps_mid: usize) -> (f64, f64, f64, f64) {
    let ocv_at = |th_n: f64, th_p: f64| params.ocp_cathode(th_p).0 - params.ocp_anode(th_n).0;

    // 1. Instantaneous polarization at t -> 0+ (tiny step dt = 0.05 s avoids concentration buildup)
    let mut p2d_init = P2dBatterySolver::new(params.clone());
    let s0 = p2d_init.step(i_app, 0.05).expect("initial P2D step");
    let eta0 = ocv_at(s0.theta_n_mean, s0.theta_p_mean) - s0.voltage_v;

    // 2. Discharge to t_mid
    let mut p2d = P2dBatterySolver::new(params.clone());
    let zero = p2d.step(0.0, 1.0).expect("zero-current init");
    let q_s0 = zero.solid_li_mol_m2;
    let q_e0 = zero.electrolyte_li_mol_m2;
    let dt = t_mid / n_steps_mid as f64;
    let res = p2d
        .discharge_constant_current(i_app, dt, n_steps_mid, 1.5)
        .expect("P2D mid-discharge");
    let last = res.steps.last().expect("final step");
    assert_eq!(res.steps.len(), n_steps_mid, "cell hit voltage cutoff before t_mid");

    let eta_mid = ocv_at(last.theta_n_mean, last.theta_p_mean) - last.voltage_v;
    let dce = res.final_ce[0] - *res.final_ce.last().unwrap();
    let li_drift = ((last.solid_li_mol_m2 - q_s0).abs() / q_s0)
        .max((last.electrolyte_li_mol_m2 - q_e0).abs() / q_e0);
    (eta0, eta_mid, dce, li_drift)
}

#[test]
fn p2d_discharge_polarization_and_electrolyte_agreement_with_comsol() {
    let data = load_dataset();
    let p_coarse = marquis2019_params(false);
    let p_fine = marquis2019_params(true);

    let mut prev_eta0 = 0.0_f64;
    let mut prev_dce = 0.0_f64;

    for cr in &data.c_rates {
        let (eta0_c, eta_mid_c, dce_c, drift_c) = run_crate(&p_coarse, cr.current_a_m2, cr.t_mid_s, 30);
        let (eta0_f, eta_mid_f, dce_f, drift_f) = run_crate(&p_fine, cr.current_a_m2, cr.t_mid_s, 60);

        // Exact solid + electrolyte lithium conservation on both meshes
        assert!(drift_c < 1.0e-8 && drift_f < 1.0e-8, "{}: Li drift coarse={drift_c:.2e}, fine={drift_f:.2e}", cr.label);

        let dce_ref = cr.ce_mid_anode_mol_m3 - cr.ce_mid_cathode_mol_m3;
        let eta0_abs_err = (eta0_f - cr.eta_initial_v).abs();
        let eta0_rel_err = eta0_abs_err / cr.eta_initial_v;
        let dce_rel_err = (dce_f - dce_ref).abs() / dce_ref;
        let eta_mid_rel_err = (eta_mid_f - cr.eta_mid_v).abs() / cr.eta_mid_v;

        println!(
            "P2D {}: eta(0+) coarse={:.5}V fine={:.5}V vs COMSOL {:.5}V (diff {:+.2} mV, {:.2}%); \
             eta(t_mid) coarse={:.5}V fine={:.5}V vs COMSOL {:.5}V ({:.2}%); \
             Delta_ce coarse={:.1} fine={:.1} vs COMSOL {:.1} mol/m^3 ({:.2}%)",
            cr.label,
            eta0_c,
            eta0_f,
            cr.eta_initial_v,
            (eta0_f - cr.eta_initial_v) * 1.0e3,
            100.0 * eta0_rel_err,
            eta_mid_c,
            eta_mid_f,
            cr.eta_mid_v,
            100.0 * eta_mid_rel_err,
            dce_c,
            dce_f,
            dce_ref,
            100.0 * dce_rel_err,
        );

        // 1. Instantaneous polarization eta(0+): agrees with COMSOL within max(3 mV, 3%) across 0.1C-3C
        let eta0_tol = (0.03 * cr.eta_initial_v).max(0.003);
        assert!(
            eta0_abs_err <= eta0_tol,
            "P2D {} eta(0+) = {:.5} V does not agree with COMSOL {:.5} V within {:.1} mV",
            cr.label,
            eta0_f,
            cr.eta_initial_v,
            eta0_tol * 1.0e3
        );

        // 2. Mesh/time-step stability between coarse and fine discretizations (< 3% shift on eta0 and Delta_ce)
        assert!(
            (eta0_f - eta0_c).abs() <= (0.03 * eta0_f).max(0.002),
            "P2D {} coarse vs fine eta(0+) mismatch: {eta0_c:.5} vs {eta0_f:.5}",
            cr.label
        );
        assert!(
            (dce_f - dce_c).abs() / dce_f < 0.05,
            "P2D {} coarse vs fine Delta_ce mismatch: {dce_c:.1} vs {dce_f:.1}",
            cr.label
        );

        // 3. Mid-discharge electrolyte salt gradient Delta c_e:
        //    At 0.1C-1C, c_e stays within ±18% of 1000 mol/m^3 so constant D_e(1000) agrees with
        //    COMSOL's Capiglia D_e(c_e) within 10%. At 2C-3C, c_e swings to 574-1502 mol/m^3,
        //    so constant-D_e deviates by up to 25%.
        let dce_tol = if cr.c_rate <= 1.0 { 0.10 } else { 0.25 };
        assert!(
            dce_rel_err <= dce_tol,
            "P2D {} mid-discharge Delta_ce = {:.1} mol/m^3 does not agree with COMSOL {:.1} mol/m^3 within {:.0}% ({:.2}%)",
            cr.label,
            dce_f,
            dce_ref,
            100.0 * dce_tol,
            100.0 * dce_rel_err
        );

        // 4. Mid-discharge total polarization eta(t_mid): within 18% at 0.1C-1C and 25% at 2C-3C
        //    (reflecting NMC vs LCO dU/dtheta reaction distribution and constant vs Capiglia kappa_e(c_e)).
        let eta_mid_tol = if cr.c_rate <= 1.0 { 0.18 } else { 0.25 };
        assert!(
            eta_mid_rel_err <= eta_mid_tol,
            "P2D {} mid-discharge eta = {:.5} V does not agree with COMSOL {:.5} V within {:.0}% ({:.2}%)",
            cr.label,
            eta_mid_f,
            cr.eta_mid_v,
            100.0 * eta_mid_tol,
            100.0 * eta_mid_rel_err
        );

        // 5. Strictly monotonic polarization and electrolyte gradient with C-rate
        assert!(eta0_f > prev_eta0, "P2D {} eta(0+) not increasing with C-rate", cr.label);
        assert!(dce_f > prev_dce, "P2D {} Delta_ce not increasing with C-rate", cr.label);
        prev_eta0 = eta0_f;
        prev_dce = dce_f;
    }
}

#[test]
fn p2d_capiglia1999_electrolyte_law_tightens_high_rate_salt_gradient() {
    let data = load_dataset();
    let mut params = marquis2019_params(true);
    params.electrolyte_law = omp::electrochem::ElectrolyteTransportLaw::Capiglia1999;

    for cr in data.c_rates.iter().filter(|c| c.c_rate >= 2.0) {
        let (eta0, eta_mid, dce, drift) = run_crate(&params, cr.current_a_m2, cr.t_mid_s, 60);
        assert!(drift < 1.0e-8, "Capiglia {}: Li drift={drift:.2e}", cr.label);
        let dce_ref = cr.ce_mid_anode_mol_m3 - cr.ce_mid_cathode_mol_m3;
        let dce_rel = (dce - dce_ref).abs() / dce_ref;
        let eta0_abs = (eta0 - cr.eta_initial_v).abs();
        let eta_mid_rel = (eta_mid - cr.eta_mid_v).abs() / cr.eta_mid_v;
        println!(
            "P2D Capiglia1999 {}: eta(0+)={eta0:.5}V (diff {:+.2} mV), eta(t_mid)={eta_mid:.5}V ({:.2}%), Delta_ce={dce:.1} vs COMSOL {dce_ref:.1} mol/m^3 ({:.2}%)",
            cr.label,
            (eta0 - cr.eta_initial_v) * 1e3,
            eta_mid_rel * 100.0,
            dce_rel * 100.0
        );
        assert!(eta0_abs <= (0.03 * cr.eta_initial_v).max(0.003), "Capiglia {} eta(0+)={eta0:.5}V vs {:.5}V", cr.label, cr.eta_initial_v);
        assert!(dce_rel <= 0.12, "Capiglia {} Delta_ce={dce:.1} vs COMSOL {dce_ref:.1} ({:.2}%)", cr.label, dce_rel * 100.0);
    }
}
