//! HCCI example: a lean (phi = 0.35) propane–air charge compressed at CR 18 (1500 rpm, 450 K
//! intake) auto-ignites with detailed Cantera GRI-Mech 3.0 kinetics without any spark or burn-rate
//! model.
//!
//! Quantitative checks against closed-form ideal-gas thermodynamics and complete-oxidation
//! stoichiometry (Heywood, *Internal Combustion Engine Fundamentals*, 2nd ed., Ch. 3 & 5;
//! Turns, *An Introduction to Combustion*, Ch. 2; Cadman et al. 2000 / Gallagher et al. 2008
//! propane autoignition window ~1050–1180 K at 40–50 bar):
//! 1. Fresh-charge & complete-combustion stoichiometry for phi = 0.35 C3H8 + 5(O2 + 3.76 N2):
//!    X_C3H8,0 = 0.35 / 24.15 = 0.014493; X_CO2,b = 1.05 / 24.50 = 0.042857;
//!    X_H2O,b = 1.40 / 24.50 = 0.057143; X_O2,b = 3.25 / 24.50 = 0.132653 (within 2%).
//! 2. Polytropic compression to TDC before ignition (r = 18, T_BDC ~ 455 K, n_poly ~ 1.32):
//!    T_TDC ~ T_BDC * r^(n-1) ~ 1140 K (±5%), P_TDC ~ 45 bar (±8%).
//! 3. Near-constant-volume autoignition energy balance & ideal-gas pressure rise:
//!    combustion efficiency Q_rel / Q_sup > 0.99, T_peak in [1950, 2250] K,
//!    P_peak ~ P_TDC * (n_prod/n_reac) * (T_peak / T_TDC) ~ 82 bar (±10%).
//! 4. Rapid volumetric HCCI phasing (CA50 in [0, 6] deg ATDC, CA10-90 < 2.0 deg), indicated
//!    efficiency in [0.38, 0.50] (below ideal Otto 1 - 18^(-0.32) = 0.603 due to Woschni heat loss),
//!    and exact IMEP * V_d == indicated work per cycle closure.

use crate::common::*;
use std::f64::consts::PI;

fn metric(r: &CaseResult, comp: &str, name: &str) -> f64 {
    r.metrics
        .iter()
        .find(|m| m.0 == comp && m.1 == name)
        .unwrap_or_else(|| {
            panic!("metric {comp}:{name} in {:?}", r.metrics.iter().map(|m| (&m.0, &m.1)).collect::<Vec<_>>())
        })
        .2
}

#[test]
fn hcci_auto_ignition() {
    if !crate::require_cantera() {
        return;
    }
    let p = demo_id("gas_hcci");
    let r = run(&p, 0);

    // 1. Exact lean propane-air stoichiometry (phi = 0.35, C3H8 + 5*(O2 + 3.76 N2) -> 3 CO2 + 4 H2O)
    let phi = 0.35_f64;
    let n_reac = phi + 5.0 * (1.0 + 3.76); // 24.15 mol
    let n_prod = 3.0 * phi + 4.0 * phi + 5.0 * (1.0 - phi) + 5.0 * 3.76; // 24.50 mol
    let x_c3h8_stoich = phi / n_reac; // 0.014493
    let x_co2_stoich = 3.0 * phi / n_prod; // 0.042857
    let x_h2o_stoich = 4.0 * phi / n_prod; // 0.057143
    let x_o2_stoich = 5.0 * (1.0 - phi) / n_prod; // 0.132653

    let xc3 = channel(&r, "Cylinder", "X C3H8");
    let xco2 = channel(&r, "Cylinder", "X CO2");
    let xh2o = channel(&r, "Cylinder", "X H2O");
    let xo2 = channel(&r, "Cylinder", "X O2");
    let x_c3_max = xc3.iter().copied().fold(f64::MIN, f64::max);
    let x_c3_min = xc3.iter().copied().fold(f64::MAX, f64::min);
    let x_co2_max = xco2.iter().copied().fold(f64::MIN, f64::max);
    let x_h2o_max = xh2o.iter().copied().fold(f64::MIN, f64::max);
    let x_o2_min = xo2.iter().copied().fold(f64::MAX, f64::min);

    assert!(
        rel(x_c3_max, x_c3h8_stoich) < 0.01,
        "initial X_C3H8 = {x_c3_max:.6} vs exact stoich {x_c3h8_stoich:.6}"
    );
    assert!(x_c3_min < 1e-4 * x_c3_max, "propane must oxidize nearly completely: min X_C3H8 = {x_c3_min:.3e}");
    // 2% tolerance covers minor CO/NOx/radical dissociation and residual-gas dilution
    assert!(rel(x_co2_max, x_co2_stoich) < 0.02, "peak X_CO2 = {x_co2_max:.6} vs stoich {x_co2_stoich:.6}");
    assert!(rel(x_h2o_max, x_h2o_stoich) < 0.02, "peak X_H2O = {x_h2o_max:.6} vs stoich {x_h2o_stoich:.6}");
    assert!(rel(x_o2_min, x_o2_stoich) < 0.02, "burned X_O2 = {x_o2_min:.6} vs stoich {x_o2_stoich:.6}");

    // 2. Polytropic compression to TDC before ignition (last complete cycle, t >= 0.10 s)
    let temp = channel(&r, "Cylinder", "temperature");
    let press_bar = channel(&r, "Cylinder", "pressure (bar)");
    let vol = channel(&r, "Cylinder", "volume");
    let q_hr = channel(&r, "Cylinder", "heat release rate");
    // Pick the BDC preceding the last combustion peak (first peak in vol within [0.10, i_peak_t]).
    let i0 = r.time.iter().position(|&ti| ti >= 0.10).expect("second cycle start");
    let i_peak_t = (i0..temp.len()).max_by(|&a, &b| temp[a].total_cmp(&temp[b])).unwrap();
    let i_bdc = (i0..=i_peak_t).max_by(|&a, &b| vol[a].total_cmp(&vol[b])).unwrap();
    let i_ign = (i_bdc..=i_peak_t).find(|&i| q_hr[i] > 1.0e4).expect("autoignition onset");

    let t_bdc = temp[i_bdc];
    let t_ign = temp[i_ign];
    let p_ign = press_bar[i_ign];
    let t_tdc_ref = t_bdc * 18.0_f64.powf(0.32); // real-gas lean propane-air gamma_eff ~ 1.32
    // 5% tolerance covers Woschni wall heat transfer and temperature-dependent gamma(T)
    assert!(
        rel(t_ign, t_tdc_ref) < 0.05,
        "pre-ignition compression T = {t_ign:.1} K vs polytropic CR=18 estimate {t_tdc_ref:.1} K"
    );
    assert!(
        (p_ign - 45.0).abs() / 45.0 < 0.08,
        "pre-ignition TDC pressure {p_ign:.2} bar vs polytropic ~45 bar"
    );

    // 3. Constant-volume combustion temperature & ideal-gas pressure rise closure
    let tmax = temp[i_peak_t];
    assert!(tmax > 1950.0 && tmax < 2250.0, "HCCI peak temperature {tmax:.1} K outside [1950, 2250] K");
    let qmax = q_hr.iter().copied().fold(f64::MIN, f64::max);
    assert!(qmax > 1.0e6, "expected rapid volumetric HCCI heat release > 1 MW, got {qmax:.3e} W");

    let pmax = metric(&r, "Cylinder", "peak pressure");
    let p_cv_ref = p_ign * (n_prod / n_reac) * (tmax / t_ign);
    // 10% tolerance accounts for finite crank rotation (~2.9 deg ATDC) and wall heat loss during burn
    assert!(
        rel(pmax, p_cv_ref) < 0.10,
        "peak pressure {pmax:.2} bar vs constant-volume ideal-gas closure {p_cv_ref:.2} bar"
    );

    // 4. Combustion efficiency, HCCI phasing, Otto efficiency ceiling, and IMEP-work identity
    let q_rel = metric(&r, "Cylinder", "fuel energy released per cycle");
    let q_sup = metric(&r, "Cylinder", "fuel energy supplied per cycle");
    assert!(q_rel / q_sup > 0.99, "incomplete fuel oxidation: Q_rel/Q_sup = {:.4}", q_rel / q_sup);

    let ca50 = metric(&r, "Cylinder", "CA50");
    let burn_dur = metric(&r, "Cylinder", "burn duration (CA10-90)");
    let apk = metric(&r, "Cylinder", "angle of peak pressure");
    assert!(ca50 > 0.0 && ca50 < 6.0, "HCCI CA50 = {ca50:.2} deg ATDC outside [0, 6] deg");
    assert!(burn_dur > 0.0 && burn_dur < 2.0, "volumetric HCCI CA10-90 = {burn_dur:.2} deg > 2 deg");
    assert!(apk > 0.0 && apk < 8.0, "peak pressure angle {apk:.2} deg outside [0, 8] deg");

    let eta_ind = metric(&r, "Cylinder", "indicated efficiency");
    let eta_otto = 1.0 - 18.0_f64.powf(-0.32); // 0.603 ideal air-standard Otto ceiling at gamma = 1.32
    assert!(
        eta_ind > 0.38 && eta_ind < 0.50 && eta_ind < eta_otto,
        "indicated efficiency {eta_ind:.4} outside expected [0.38, 0.50] (Otto ceiling {eta_otto:.3})"
    );

    let imep_pa = metric(&r, "Cylinder", "IMEP");
    let imep_bar = metric(&r, "Cylinder", "IMEP (net, last cycle)");
    let work_j = metric(&r, "Cylinder", "indicated work per cycle");
    let v_disp = 0.25 * PI * 0.086_f64.powi(2) * 0.086;
    assert!(rel(imep_pa * v_disp, work_j) < 1e-3, "IMEP*V_d = {:.3} J vs work {work_j:.3} J", imep_pa * v_disp);
    assert!(imep_bar > 2.5 && imep_bar < 5.0, "HCCI net IMEP {imep_bar:.3} bar outside [2.5, 5.0] bar");
}
