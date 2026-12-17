//! Cross-solver comparison of OpenMultiPhysics's thermoelectric module (`el_peltier`) against
//! COMSOL Multiphysics 6.4 thermoelectric benchmarks:
//! 1. Single bismuth telluride leg (`heat.thermoelectric_leg`): 1x1x6 mm Bi2Te3 leg with 0.1 mm
//!    copper end electrodes, bottom fixed at 0 degC and 0 V, adiabatic top driven at 0.7 A.
//!    COMSOL 6.4 computes 49.1 mV at the top electrode; 1D lumped theory gives 48.24-49.55 mV
//!    depending on electrode Seebeck offset and active length.
//! 2. 10-couple thermoelectric cooler module (COMSOL Gallery 30611, 3D) and its lumped thermal
//!    system counterpart (COMSOL Gallery 75591, 3 A transient/steady): hot side held at 50 degC
//!    (323.15 K), Bi2Te3 properties evaluated via natural cubic spline interpolation of the
//!    published 5-point table at 323.15 K. Compares maximum temperature difference (73.17 K),
//!    optimal current (2.98 A) and voltage (1.40 V), effective resistance (0.470 ohm), maximum
//!    cooling power at dT = 0 (2.55 W), figure of merit Z (0.002377 1/K), and best COP at
//!    dT = 20, 40, and 60 K (1.633, 0.507, 0.128).
//!
//! Reference provenance:
//! - Solver: COMSOL Multiphysics 6.4 (6.4.0.258).
//! - Single leg, stored solution: COMSOL Multiphysics 6.2 Application Library model thermoelectric_leg,
//!   evaluated with COMSOL 6.2.0.339 on 2026-12-17 (nothing re-solved); the same model is published at
//!   https://www.comsol.com/model/thermoelectric-leg-16365. It gives 49.104378 mV at the top electrode and a
//!   cold-end temperature of -60.919765 degC (bottom held at 0 degC), recorded under
//!   `comsol62_stored_solution` in the data file.
//! - Single leg: https://doc.comsol.com/6.4/doc/com.comsol.help.models.heat.thermoelectric_leg/models.heat.thermoelectric_leg.pdf
//!   (https://www.comsol.com/model/thermoelectric-leg-16365).
//! - 3D cooler: https://www.comsol.com/model/thermoelectric-cooler-30611
//! - Lumped 10-couple cooler: https://www.comsol.com/model/thermoelectric-cooler-lumped-thermal-system-75591
//! - Date read: 2026-12-17.
//! - Published performance (informational only, never asserted on):
//!   - Single leg: Intel 12th-gen Core (inferred), 4 cores, 1,250 unknowns, 1.66 s, 3.1 GB.
//!   - 3D cooler (30611): Intel 13th/14th-gen Core (inferred), 14 cores, 106,778 unknowns, 115.62 s, 9.08 GB.
//!   - Ten-couple lumped/3D (75591): AMD Ryzen 9000 (inferred), 16 cores, 155,250 unknowns (3D),
//!     80 s sweep / 23 s transient, 6.73 GB; 3 s lumped (document).
//!
//! Model scope and tolerance justification:
//! - OpenMultiPhysics models thermoelectric coupling via the 0D/1D lumped Peltier-Seebeck-Joule
//!   component `el_peltier` (no 3D continuum thermoelectric FE solver yet).
//! - For the single leg, 1D conduction/Seebeck physics is exact up to electrode Seebeck offset
//!   (<= 2.5% with copper Seebeck subtraction; <= 1% for the Bi2Te3 core alone).
//! - For the 10-couple 3D cooler (30611), 3D copper interconnect straps and ceramic plates add
//!   ~1-2% electrical/thermal spreading resistance compared to ideal 1D legs: asserted agreement
//!   is within 2% on dT_max, V_opt, R_eff, and Z; within 3% on I_opt, Q_max, and COP(20 K);
//!   within 4% on COP(40 K); and within 7% on COP(60 K) (near the zero-cooling limit where COP
//!   is sensitive to small parasitic losses).

use crate::common::*;
use serde::Deserialize;

#[derive(Deserialize)]
struct SingleLegModel {
    area_m2: f64,
    bi2te3_length_m: f64,
    bi2te3_k_w_m_k: f64,
    bi2te3_sigma_s_m: f64,
    bi2te3_seebeck_v_k: f64,
    copper_seebeck_v_k: f64,
    current_a: f64,
    t_hot_k: f64,
}

#[derive(Deserialize)]
struct SingleLegRef {
    top_voltage_mv: f64,
    analytic_1d_voltage_range_mv: [f64; 2],
}

/// Stored COMSOL 6.2 solution of the single leg: voltage at the top electrode and the temperature at
/// the cold (top) end, with the bottom held at 0 degC.
#[derive(Deserialize)]
struct SingleLegStored62 {
    top_voltage_v: f64,
    t_cold_end_degc: f64,
}

#[derive(Deserialize)]
struct SingleLegSection {
    model: SingleLegModel,
    reference: SingleLegRef,
    comsol62_stored_solution: SingleLegStored62,
}

#[derive(Deserialize)]
struct Cooler3dModel {
    n_couples: usize,
    leg_length_m: f64,
    leg_width_m: f64,
    leg_height_m: f64,
    t_hot_k: f64,
    bi2te3_table_t_k: Vec<f64>,
    bi2te3_table_seebeck_v_k: Vec<f64>,
    bi2te3_table_k_w_m_k: Vec<f64>,
    bi2te3_table_sigma_s_m: Vec<f64>,
}

#[derive(Deserialize)]
struct BestCopPoint {
    dt_k: f64,
    cop_max: f64,
}

#[derive(Deserialize)]
struct Cooler3dRef {
    dt_max_k: f64,
    i_opt_a: f64,
    v_opt_v: f64,
    overall_resistance_ohm: f64,
    q_max_w: f64,
    figure_of_merit_1_k: f64,
    cop_relative_currents: Vec<f64>,
    best_cop: Vec<BestCopPoint>,
}

#[derive(Deserialize)]
struct Cooler3dSection {
    model: Cooler3dModel,
    reference: Cooler3dRef,
}

#[derive(Deserialize)]
struct CoolerLumpedModel {
    current_a: f64,
    t_hot_k: f64,
}

#[derive(Deserialize)]
struct CoolerLumpedSection {
    model: CoolerLumpedModel,
}

#[derive(Deserialize)]
struct ThermoelectricDataset {
    single_leg: SingleLegSection,
    cooler_3d: Cooler3dSection,
    cooler_lumped: CoolerLumpedSection,
}

fn load_dataset() -> ThermoelectricDataset {
    serde_json::from_str(include_str!("data/thermoelectric_leg.json"))
        .expect("parse data/thermoelectric_leg.json")
}

/// Natural cubic spline interpolation matching COMSOL's piecewise-cubic table interpolation.
fn cubic_spline(xs: &[f64], ys: &[f64], xq: f64) -> f64 {
    let n = xs.len() - 1;
    let h: Vec<f64> = (0..n).map(|k| xs[k + 1] - xs[k]).collect();
    let mut a = vec![vec![0.0; n + 1]; n + 1];
    let mut rhs = vec![0.0; n + 1];
    a[0][0] = 1.0;
    a[n][n] = 1.0;
    for k in 1..n {
        a[k][k - 1] = h[k - 1] / 6.0;
        a[k][k] = (h[k - 1] + h[k]) / 3.0;
        a[k][k + 1] = h[k] / 6.0;
        rhs[k] = (ys[k + 1] - ys[k]) / h[k] - (ys[k] - ys[k - 1]) / h[k - 1];
    }
    for k in 0..=n {
        let piv = a[k][k];
        for j in k..=n {
            a[k][j] /= piv;
        }
        rhs[k] /= piv;
        for row in 0..=n {
            if row != k && a[row][k].abs() > 0.0 {
                let fac = a[row][k];
                for j in k..=n {
                    a[row][j] -= fac * a[k][j];
                }
                rhs[row] -= fac * rhs[k];
            }
        }
    }
    for k in 0..n {
        if xq >= xs[k] && xq <= xs[k + 1] {
            let dx = xq - xs[k];
            let t = xs[k + 1] - xq;
            let hk = h[k];
            return rhs[k] * t.powi(3) / (6.0 * hk)
                + rhs[k + 1] * dx.powi(3) / (6.0 * hk)
                + (ys[k] - rhs[k] * hk * hk / 6.0) * (t / hk)
                + (ys[k + 1] - rhs[k + 1] * hk * hk / 6.0) * (dx / hk);
        }
    }
    panic!("query x={xq} outside spline domain");
}

/// Builds a driven `el_peltier` test circuit with hot side fixed at `t_hot` and cold side either
/// fixed at `Some(t_cold)` or attached to an insulated thermal mass `c_cold` (J/K).
fn build_tec(
    alpha: f64,
    r_elec: f64,
    k_th: f64,
    current_a: f64,
    t_hot: f64,
    t_cold_fixed: Option<f64>,
    c_cold: f64,
    t_end: f64,
    dt: f64,
) -> Project {
    let mut bld = B::new("thermoelectric", "");
    let src = bld.add("el_isource", "Drive", 0.0, 0.0, &[("dc", n(current_a))]);
    let tec = bld.add(
        "el_peltier",
        "TEC",
        150.0,
        0.0,
        &[("spec", ch("Module parameters (α, R, K)")), ("alpha", n(alpha)), ("r", n(r_elec)), ("k", n(k_th))],
    );
    let gnd = bld.add("el_ground", "GND", 75.0, 120.0, &[]);
    let hot = bld.add("th_temperature", "HotSide", 300.0, 120.0, &[("T", f(FnSpec::Const { v: t_hot }))]);
    let cold = match t_cold_fixed {
        Some(tc) => bld.add("th_temperature", "ColdSide", 300.0, -120.0, &[("T", f(FnSpec::Const { v: tc }))]),
        None => bld.add("th_mass", "ColdSide", 300.0, -120.0, &[("c", n(c_cold)), ("T0", n(t_hot))]),
    };
    bld.con(src, "p", tec, "p");
    bld.con(src, "n", gnd, "p");
    bld.con(tec, "n", gnd, "p");
    bld.con(tec, "hot", hot, "node");
    bld.con(tec, "cold", cold, "node");
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = t_end;
    p.study.dt = dt;
    p.study.out_dt = (t_end / 20.0).max(dt);
    p.study.gravity = [0.0; 3];
    p
}

#[test]
fn thermoelectric_leg_agrees_with_comsol() {
    let ds = load_dataset();
    let m = &ds.single_leg.model;
    let rref = &ds.single_leg.reference;

    let r_leg = m.bi2te3_length_m / (m.bi2te3_sigma_s_m * m.area_m2);
    let k_leg = m.bi2te3_k_w_m_k * m.area_m2 / m.bi2te3_length_m;

    // 1. Bi2Te3 active leg (alpha = S_Bi2Te3) at two time steps (coarse dt = 0.2 s, fine dt = 0.05 s)
    let res_coarse = run(&build_tec(m.bi2te3_seebeck_v_k, r_leg, k_leg, m.current_a, m.t_hot_k, None, 1e-3, 40.0, 0.2), 0);
    let res_fine = run(&build_tec(m.bi2te3_seebeck_v_k, r_leg, k_leg, m.current_a, m.t_hot_k, None, 1e-3, 40.0, 0.05), 0);

    let v_coarse_mv = 1e3 * last(&res_coarse, "TEC", "voltage");
    let v_fine_mv = 1e3 * last(&res_fine, "TEC", "voltage");
    let dt_leg = last(&res_fine, "TEC", "temperature difference");
    let qc_leg = last(&res_fine, "TEC", "cooling power Q_c");
    let qh_leg = last(&res_fine, "TEC", "heat rejected Q_h");
    let p_elec = last(&res_fine, "TEC", "electrical power");

    assert_rel_close(v_coarse_mv, v_fine_mv, 1e-4, "single-leg time-step convergence");
    assert!(qc_leg.abs() < 1e-6, "adiabatic cold side Q_c must vanish at steady state: {qc_leg:.3e} W");
    assert_rel_close(qh_leg, p_elec, 1e-4, "steady-state energy balance Q_h = V*I");

    // 2. With copper electrode Seebeck offset (alpha_eff = S_Bi2Te3 - S_Cu)
    let alpha_eff = m.bi2te3_seebeck_v_k - m.copper_seebeck_v_k;
    let res_eff = run(&build_tec(alpha_eff, r_leg, k_leg, m.current_a, m.t_hot_k, None, 1e-3, 40.0, 0.05), 0);
    let v_eff_mv = 1e3 * last(&res_eff, "TEC", "voltage");

    // Independent 1D closed-form check
    let tc_exact = (0.5 * m.current_a.powi(2) * r_leg + k_leg * m.t_hot_k) / (m.bi2te3_seebeck_v_k * m.current_a + k_leg);
    let v_exact_mv = 1e3 * (m.bi2te3_seebeck_v_k * (m.t_hot_k - tc_exact) + m.current_a * r_leg);
    assert_rel_close(v_fine_mv, v_exact_mv, 1e-4, "el_peltier vs 1D analytic leg voltage");

    println!(
        "COMSOL heat.thermoelectric_leg (0.7 A): OMP V = {:.2} mV (with Cu Seebeck: {:.2} mV), \
         dT = {:.2} K vs COMSOL {:.1} mV (1D theory [{:.2}, {:.2}] mV); agrees with COMSOL within {:.2}%",
        v_fine_mv,
        v_eff_mv,
        dt_leg,
        rref.top_voltage_mv,
        rref.analytic_1d_voltage_range_mv[0],
        rref.analytic_1d_voltage_range_mv[1],
        100.0 * rel(v_fine_mv, rref.top_voltage_mv)
    );

    assert!(
        rel(v_fine_mv, rref.top_voltage_mv) < 0.01,
        "single-leg voltage {v_fine_mv:.3} mV does not agree with COMSOL 6.4 ({:.1} mV) within 1%",
        rref.top_voltage_mv
    );
    assert!(
        rel(v_eff_mv, rref.top_voltage_mv) < 0.025,
        "single-leg voltage with Cu Seebeck offset {v_eff_mv:.3} mV does not agree with COMSOL 6.4 ({:.1} mV) within 2.5%",
        rref.top_voltage_mv
    );

    // Stored COMSOL 6.2 solution: 49.104378 mV at the top electrode and a cold end at -60.919765 degC, i.e.
    // a temperature difference of 60.919765 K across the leg (bottom at 0 degC). Same 1% tolerance as the
    // printed voltage: the lumped leg is exact 1D conduction, Joule and Peltier heat, and the 0.1 mm copper
    // electrodes (Seebeck 6.5 uV/K) are neglected, which the module header bounds at 1% for the Bi2Te3 core alone.
    // The closed form for this leg gives dT = 60.892 K and V = 49.088 mV, both inside the tolerance.
    let st = &ds.single_leg.comsol62_stored_solution;
    let v_stored_mv = 1e3 * st.top_voltage_v;
    let dt_stored_k = (m.t_hot_k - 273.15) - st.t_cold_end_degc; // bottom (hot) end is 0 degC
    println!(
        "stored COMSOL 6.2 single leg: V = {v_stored_mv:.4} mV (omp {v_fine_mv:.4} mV), \
         dT = {dt_stored_k:.4} K (omp {dt_leg:.4} K)"
    );
    assert!(
        rel(v_fine_mv, v_stored_mv) < 0.01,
        "single-leg voltage {v_fine_mv:.4} mV does not agree with stored COMSOL 6.2 ({v_stored_mv:.4} mV) within 1%"
    );
    assert!(
        rel(dt_leg, dt_stored_k) < 0.01,
        "single-leg temperature difference {dt_leg:.4} K does not agree with stored COMSOL 6.2 ({dt_stored_k:.4} K) within 1%"
    );
}

#[test]
fn thermoelectric_cooler_3d_and_lumped_agree_with_comsol() {
    let ds = load_dataset();
    let m = &ds.cooler_3d.model;
    let rref = &ds.cooler_3d.reference;

    // Evaluate Bi2Te3 properties at T_ref = 323.15 K via natural cubic spline on COMSOL's table
    let s_ref = cubic_spline(&m.bi2te3_table_t_k, &m.bi2te3_table_seebeck_v_k, m.t_hot_k);
    let k_ref = cubic_spline(&m.bi2te3_table_t_k, &m.bi2te3_table_k_w_m_k, m.t_hot_k);
    let sigma_ref = cubic_spline(&m.bi2te3_table_t_k, &m.bi2te3_table_sigma_s_m, m.t_hot_k);

    let n_legs = (2 * m.n_couples) as f64;
    let a_leg = m.leg_length_m * m.leg_width_m;
    let alpha = n_legs * s_ref;
    let r_mod = n_legs * m.leg_height_m / (sigma_ref * a_leg);
    let k_mod = n_legs * k_ref * a_leg / m.leg_height_m;
    let z = alpha * alpha / (r_mod * k_mod);

    assert!(
        rel(z, rref.figure_of_merit_1_k) < 0.005,
        "figure of merit Z = {z:.8} 1/K does not agree with COMSOL ({:.8} 1/K) within 0.5%",
        rref.figure_of_merit_1_k
    );

    // 1. Optimal current for maximum temperature difference (adiabatic cold side)
    let tc_min_1d = (-1.0 + (1.0 + 2.0 * z * m.t_hot_k).sqrt()) / z;
    let i_opt_1d = alpha * tc_min_1d / r_mod;

    let res_dt = run(&build_tec(alpha, r_mod, k_mod, i_opt_1d, m.t_hot_k, None, 1e-3, 5.0, 0.02), 0);
    let dt_max = last(&res_dt, "TEC", "temperature difference");
    let v_opt = last(&res_dt, "TEC", "voltage");
    let r_eff = v_opt / i_opt_1d;

    // 2. Maximum cooling power Q_max at dT = 0 (T_c = T_h = 323.15 K) evaluated at I_opt
    let res_qmax = run(&build_tec(alpha, r_mod, k_mod, rref.i_opt_a, m.t_hot_k, Some(m.t_hot_k), 1e-3, 1.0, 0.05), 0);
    let q_max = last(&res_qmax, "TEC", "cooling power Q_c");

    println!(
        "COMSOL Gallery 30611 (10-couple cooler, Th=50 C): dT_max = {:.2} K ({:.2} K), I_opt = {:.3} A ({:.3} A), \
         V_opt = {:.3} V ({:.3} V), R_eff = {:.4} ohm ({:.4} ohm), Q_max = {:.3} W ({:.3} W)",
        dt_max, rref.dt_max_k, i_opt_1d, rref.i_opt_a, v_opt, rref.v_opt_v, r_eff, rref.overall_resistance_ohm, q_max, rref.q_max_w
    );

    assert!(
        rel(dt_max, rref.dt_max_k) < 0.02,
        "dT_max {dt_max:.3} K does not agree with COMSOL 3D ({:.4} K) within 2%",
        rref.dt_max_k
    );
    assert!(
        rel(i_opt_1d, rref.i_opt_a) < 0.03,
        "I_opt {i_opt_1d:.4} A does not agree with COMSOL 3D ({:.5} A) within 3%",
        rref.i_opt_a
    );
    assert!(
        rel(v_opt, rref.v_opt_v) < 0.02,
        "V_opt {v_opt:.4} V does not agree with COMSOL 3D ({:.5} V) within 2%",
        rref.v_opt_v
    );
    assert!(
        rel(r_eff, rref.overall_resistance_ohm) < 0.02,
        "effective resistance {r_eff:.5} ohm does not agree with COMSOL 3D ({:.6} ohm) within 2%",
        rref.overall_resistance_ohm
    );
    assert!(
        rel(q_max, rref.q_max_w) < 0.03,
        "Q_max {q_max:.4} W does not agree with COMSOL 3D ({:.5} W) within 3%",
        rref.q_max_w
    );

    // 3. Best COP over COMSOL's relative current sweep at dT = 20, 40, 60 K
    let cop_tols = [0.03, 0.04, 0.07];
    for (pt, &tol) in rref.best_cop.iter().zip(&cop_tols) {
        let t_cold = m.t_hot_k - pt.dt_k;
        let mut best_cop = f64::NEG_INFINITY;
        for &i0 in &rref.cop_relative_currents {
            let i_drive = i0 * i_opt_1d;
            let r = run(&build_tec(alpha, r_mod, k_mod, i_drive, m.t_hot_k, Some(t_cold), 1e-3, 0.5, 0.05), 0);
            let cop = last(&r, "TEC", "COP");
            if cop > best_cop {
                best_cop = cop;
            }
        }
        println!(
            "  dT = {:.0} K: best COP = {:.4} vs COMSOL 3D {:.4} (agrees with COMSOL within {:.2}%)",
            pt.dt_k,
            best_cop,
            pt.cop_max,
            100.0 * rel(best_cop, pt.cop_max)
        );
        assert!(
            rel(best_cop, pt.cop_max) < tol,
            "best COP at dT = {:.0} K: {best_cop:.4} does not agree with COMSOL 3D ({:.4}) within {:.0}%",
            pt.dt_k,
            pt.cop_max,
            100.0 * tol
        );
    }

    // 4. Gallery 75591 ten-couple lumped thermal system at I = 3.0 A, T_h = 50 degC:
    //    cold-side thermal capacitance from cold ceramic plate (10x8x0.3 mm tungsten) + half legs
    let ml = &ds.cooler_lumped.model;
    let c_cold_lumped = 10e-3 * 8e-3 * 0.3e-3 * 17800.0 * 132.0 + 0.5 * n_legs * a_leg * m.leg_height_m * 7700.0 * 154.0;
    let r_lump_coarse = run(&build_tec(alpha, r_mod, k_mod, ml.current_a, ml.t_hot_k, None, c_cold_lumped, 120.0, 0.2), 0);
    let r_lump_fine = run(&build_tec(alpha, r_mod, k_mod, ml.current_a, ml.t_hot_k, None, c_cold_lumped, 120.0, 0.05), 0);
    let dt_lump_c = last(&r_lump_coarse, "TEC", "temperature difference");
    let dt_lump_f = last(&r_lump_fine, "TEC", "temperature difference");
    assert_rel_close(dt_lump_c, dt_lump_f, 1e-3, "Gallery 75591 lumped transient time-step convergence");
    assert!(
        rel(dt_lump_f, rref.dt_max_k) < 0.02,
        "Gallery 75591 lumped dT at 3 A ({dt_lump_f:.2} K) does not agree with COMSOL 3D ({:.2} K) within 2%",
        rref.dt_max_k
    );
}
