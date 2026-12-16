//! Liquid network in a Static study with a heated thermal node (example `hyd_static_cold_plate_heated_node`): water at
//! 300 K from a supply boundary, a pump, a pipe and a cold plate (bench conductance 200 W/K at 10 L/min, UA ∝ flow^0.8,
//! three liquid cells) on a 3000 J/K node that a 3 kW source heats. The Static study iterates the steady liquid network
//! against the wall temperature of the thermal network.
//!
//! References (energy balance and a well-mixed cell chain, textbook ε-NTU / heat-exchanger theory):
//! * The plate takes the source heat out of the node: the channel 'heat to the liquid' is 3000 W (the node has no other
//!   path), tolerance 10⁻³.
//! * Liquid side: ṁ·c_p·(T_out − T_in) = Q + Δp·V̇ (the pressure-drop dissipation of the plate heats the liquid), using
//!   Water properties at the mean liquid state (T_mean, p_mean). Because ColdPlate drains directly into a fixed-300 K
//!   return reservoir, `outlet temperature` must report the exiting fluid cell temperature (≈ 302.36 K), not the
//!   reservoir boundary temperature (300 K). Tolerance 0.5 %.
//! * Wall conductance of the bench model: G = UA·(ṁ/ṁ_rated)^0.8, tolerance 0.5 %.
//! * N well-mixed cells in series, each G/N, with the wall at T_w: ṁ c_p (T_j − T_{j−1}) = (G/N)(T_w − T_j) + q_diss/N,
//!   so T_w − T_out = a^N (T_w − T_in) (up to the ~0.6 % dissipation term) with a = ṁ c_p / (ṁ c_p + G/N), and
//!   T_w = T_in + Q / (ṁ c_p (1 − a^N)). Tolerance 0.5 % on both (with exact water properties).
//! * The Static result (node temperature, outlet temperature, flow and plate heat) equals the end state of a Transient
//!   run of the same model within 0.5 % (the run is ~20 time constants of C/(ε ṁ c_p) ≈ 11 s long).

use crate::common::*;

const N_CELLS: i32 = 3;
const P_HEAT: f64 = 3000.0;

#[test]
fn static_cold_plate_balances_the_heat_and_matches_the_transient_end_state() {
    let st = run(&demo_id("hyd_static_cold_plate_heated_node"), 0);
    let q_l = last(&st, "ColdPlate", "flow") / 60000.0; // m³/s
    let (t_in, t_out) = (last(&st, "ColdPlate", "inlet temperature"), last(&st, "ColdPlate", "outlet temperature"));
    let t_w = last(&st, "Module", "temperature");
    assert!(last(&st, "ColdPlate", "flow") > 5.0, "no flow: {} L/min", last(&st, "ColdPlate", "flow"));
    assert!((t_in - 300.0).abs() < 0.2, "inlet temperature {t_in} K (supply 300 K, the pump loss warms it by ~0.01 K)");
    assert!(
        t_out > t_in + 1.5,
        "outlet temperature {t_out} K did not rise above inlet {t_in} K (fixed return reservoir leaked into channel?)"
    );

    let water = omp::hyd::fluid::fluid("Water").expect("water properties");
    let t_mean = 0.5 * (t_in + t_out);
    let dp = last(&st, "ColdPlate", "pressure drop");
    let p_mean = 1.0e5 + 0.5 * dp;
    let rho = water.rho(t_mean, p_mean);
    let cp = water.cp(t_mean);
    let m = rho * q_l;

    // heat from the node into the liquid is the source power
    let q_plate = last(&st, "ColdPlate", "heat to the liquid");
    assert!(rel(q_plate, P_HEAT) < 1e-3, "heat to the liquid {q_plate} W vs source {P_HEAT} W");
    // the plate reads the temperature of its thermal node
    assert!(
        (last(&st, "ColdPlate", "wall temperature") - t_w).abs() < 0.01,
        "wall temperature {} vs node {t_w}",
        last(&st, "ColdPlate", "wall temperature")
    );

    // liquid side: m c_p dT = Q + dp V̇
    let q_liq = m * cp * (t_out - t_in);
    let q_ref = q_plate + dp * q_l;
    assert!(
        rel(q_liq, q_ref) < 5e-3,
        "liquid gains {q_liq} W vs Q + dp V = {q_ref} W (flow {} L/min, dT {} K)",
        q_l * 60000.0,
        t_out - t_in
    );

    // bench wall conductance
    let g = last(&st, "ColdPlate", "wall conductance");
    let g_ref = 200.0 * (q_l * 60000.0 / 10.0).powf(0.8);
    assert!(rel(g, g_ref) < 5e-3, "wall conductance {g} W/K vs UA (V/10 L/min)^0.8 = {g_ref} W/K");

    // chain of well-mixed cells: T_w - T_out = a^N (T_w - T_in), T_w = T_in + Q / (m cp (1 - a^N))
    let mcp = m * cp;
    let a = mcp / (mcp + g / f64::from(N_CELLS));
    let aj = a.powi(N_CELLS);
    assert!(
        rel(t_w - t_out, aj * (t_w - t_in)) < 5e-3,
        "T_w - T_out = {} K vs a^N (T_w - T_in) = {} K (a = {a})",
        t_w - t_out,
        aj * (t_w - t_in)
    );
    let rise = q_plate / (mcp * (1.0 - aj));
    assert!(
        rel(t_w - t_in, rise) < 5e-3,
        "node rise above the inlet {} K vs Q / (m cp (1 - a^N)) = {rise} K",
        t_w - t_in
    );

    // the Static result is the end state of the transient run (including exiting outlet temperature)
    let mut p = demo_id("hyd_static_cold_plate_heated_node");
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 250.0;
    p.study.dt = 0.25;
    p.study.out_dt = 10.0;
    let tr = run(&p, 0);
    let (tw_tr, tin_tr, tout_tr) = (
        last(&tr, "Module", "temperature"),
        last(&tr, "ColdPlate", "inlet temperature"),
        last(&tr, "ColdPlate", "outlet temperature"),
    );
    assert!(
        rel(tw_tr - tin_tr, t_w - t_in) < 5e-3,
        "transient node rise {} K vs static {} K",
        tw_tr - tin_tr,
        t_w - t_in
    );
    assert!(
        rel(tout_tr - tin_tr, t_out - t_in) < 5e-3,
        "transient liquid rise {} K vs static {} K",
        tout_tr - tin_tr,
        t_out - t_in
    );
    assert!(
        rel(last(&tr, "ColdPlate", "flow"), last(&st, "ColdPlate", "flow")) < 5e-3,
        "transient flow {} vs static {} L/min",
        last(&tr, "ColdPlate", "flow"),
        last(&st, "ColdPlate", "flow")
    );
    assert!(
        rel(last(&tr, "ColdPlate", "heat to the liquid"), q_plate) < 5e-3,
        "transient plate heat {} W vs static {q_plate} W",
        last(&tr, "ColdPlate", "heat to the liquid")
    );
    // the node has settled in the transient run
    let tw_series = channel(&tr, "Module", "temperature");
    let k = tw_series.len() - 1;
    assert!(
        (tw_series[k] - tw_series[k - 3]).abs() < 0.01,
        "transient run not settled: {} → {} K",
        tw_series[k - 3],
        tw_series[k]
    );
}
