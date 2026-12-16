//! Plunger pump element on a Chrono camshaft (example `hyd_plunger_shaft_driven_cycloidal_cam_table`): a speed motor holds
//! the camshaft at 600 rpm, the plunger (8 mm bore, tabulated cycloidal lobe of 8 mm lift) delivers diesel test oil from a
//! 4 bar gallery through a delivery valve into a 300 bar rail. One revolution (0.1 s) is one stroke.
//!
//! References (virtual work of the cam, first law of the pump):
//! * The cam carries the plunger force F = (p − p_atm)·A_p, so the work of one revolution is the integral of F dh over
//!   the lift h of the cam table, and equally ∫ M ω dt with the cam torque M = F dh/dθ and ω = 2π·10 rad/s. The two
//!   integrals (chamber pressure times lift change, and torque times speed) agree to 1 % (samples every 0.1 ms, one
//!   thousand per revolution).
//! * The 'hydraulic power' channel (F times plunger speed) integrates to the same work (1 %), and so does the power of
//!   the speed motor that holds the shaft (0.5 %: the torque is exchanged once per step at constant speed).
//! * First law of the periodic chamber control volume: over one complete stroke (V_c and p_c return to their initial
//!   values), the cam work equals the sum of useful work delivered against the rail plus every hydraulic dissipation
//!   and elastic compression hysteresis term of the chamber:
//!     W_cam = (p_rail − p_gal)·V_del + ∫(p_c − p_rail)·Q_del dt + ∫(p_c − p_gal)·(−Q_port) dt
//!             + ∫(p_c − p_gal)·Q_leak dt + ∮(p_c − p_gal)·(V_c / B(p_c)) dp_c,
//!   where B(p) = B_0(40 °C) + 9·(p − p_atm) is the Tait bulk modulus of ISO 4113 diesel oil (1.365 GPa at 40 °C).
//!   The five terms close W_cam to within 0.5 % (measured: 0.05 % on the 0.1 ms samples), replacing any heuristic loss
//!   bound, with each loss term strictly positive and W_cam > W_rail.
//! * The delivery of the revolution is the reported 'delivery per stroke' (2 %), and the plunger cannot deliver more than
//!   its geometric stroke A_p (h_spill − h_close) = 175.9 mm³ (port closes at 2.5 mm, spills at 6 mm).

use crate::common::*;

const A_P: f64 = std::f64::consts::PI / 4.0 * 8.0e-3 * 8.0e-3;
const OMEGA: f64 = 62.83185307;
const P_ATM: f64 = 101325.0;

#[test]
fn cam_work_of_a_stroke_is_the_pressure_work_on_the_plunger_and_covers_the_rail_work() {
    let r = run(&demo_id("hyd_plunger_shaft_driven_cycloidal_cam_table"), 0);
    let t = &r.time;
    // third revolution: 0.2 … 0.3 s starts at the cam angle 0 (bottom dead centre) in a settled cycle
    let (t0, t1) = (0.2 - 1e-9, 0.3 + 1e-9);
    let idx: Vec<usize> = (0..t.len()).filter(|&k| t[k] >= t0 && t[k] <= t1).collect();
    assert!(idx.len() > 900, "{} samples in one revolution", idx.len());
    let tq = channel(&r, "Plunger", "torque");
    let hp = channel(&r, "Plunger", "hydraulic power");
    let pc = channel(&r, "Plunger", "chamber pressure");
    let lift = channel(&r, "Plunger", "lift"); // mm
    let qd = channel(&r, "Plunger", "delivery flow"); // L/min
    let pm = channel(&r, "Cam drive", "power");
    let trap = |y: &Vec<f64>| -> f64 { idx.windows(2).map(|w| 0.5 * (y[w[0]] + y[w[1]]) * (t[w[1]] - t[w[0]])).sum() };

    let w_torque = OMEGA * trap(&tq);
    // F dh with the pressure at the middle of each lift step
    let w_force: f64 =
        idx.windows(2).map(|w| ((0.5 * (pc[w[0]] + pc[w[1]]) - P_ATM) * A_P) * (lift[w[1]] - lift[w[0]]) * 1e-3).sum();
    let w_hyd = trap(&hp);
    let w_motor = trap(&pm);
    assert!(w_torque > 3.0 && w_torque < 8.0, "cam work of one revolution {w_torque} J (rail work ≈ 5 J)");
    assert!(rel(w_force, w_torque) < 0.01, "∮ F dh = {w_force} J vs ∫ M ω dt = {w_torque} J");
    assert!(rel(w_hyd, w_torque) < 0.01, "∫ hydraulic power dt = {w_hyd} J vs ∫ M ω dt = {w_torque} J");
    assert!(rel(w_motor, w_torque) < 5e-3, "motor work {w_motor} J vs cam work {w_torque} J");

    // delivered volume of the revolution and exact periodic chamber first-law energy budget
    let v_del = trap(&qd) / 60000.0; // m³
    assert!(
        v_del * 1e9 > 100.0 && v_del * 1e9 < 175.9,
        "delivered volume {} mm³ (geometric stroke 175.9 mm³)",
        v_del * 1e9
    );
    let stroke = channel(&r, "Plunger", "delivery per stroke");
    // the metric is latched at bottom dead centre: read it just after the end of the revolution
    let k_end = t.iter().position(|&x| x >= 0.305).unwrap();
    assert!(
        rel(stroke[k_end], v_del * 1e9) < 0.02,
        "delivery per stroke {} mm³ vs ∫ delivery flow dt = {} mm³",
        stroke[k_end],
        v_del * 1e9
    );

    let (p_gal, p_rail) = (4.0e5, 300.0e5);
    let vc = channel(&r, "Plunger", "chamber volume"); // mm³
    let qp = channel(&r, "Plunger", "port flow"); // L/min (positive into chamber)
    let ql = channel(&r, "Plunger", "leakage"); // L/min (positive out of chamber)
    let fl = omp::hyd::fluid::fluid("Diesel fuel (ISO 4113 test oil)").expect("ISO 4113 oil");

    let w_rail = (p_rail - p_gal) * v_del;
    let w_del_loss: f64 = idx
        .windows(2)
        .map(|w| {
            0.5 * ((pc[w[0]] - p_rail) * qd[w[0]] + (pc[w[1]] - p_rail) * qd[w[1]]) / 60000.0 * (t[w[1]] - t[w[0]])
        })
        .sum();
    let w_port_loss: f64 = idx
        .windows(2)
        .map(|w| {
            0.5 * ((pc[w[0]] - p_gal) * (-qp[w[0]]) + (pc[w[1]] - p_gal) * (-qp[w[1]])) / 60000.0 * (t[w[1]] - t[w[0]])
        })
        .sum();
    let w_leak_loss: f64 = idx
        .windows(2)
        .map(|w| 0.5 * ((pc[w[0]] - p_gal) * ql[w[0]] + (pc[w[1]] - p_gal) * ql[w[1]]) / 60000.0 * (t[w[1]] - t[w[0]]))
        .sum();
    let w_comp: f64 = idx
        .windows(2)
        .map(|w| {
            let f0 = vc[w[0]] * 1e-9 * (pc[w[0]] - p_gal) / fl.bulk(313.15, pc[w[0]].max(P_ATM));
            let f1 = vc[w[1]] * 1e-9 * (pc[w[1]] - p_gal) / fl.bulk(313.15, pc[w[1]].max(P_ATM));
            0.5 * (f0 + f1) * (pc[w[1]] - pc[w[0]])
        })
        .sum();
    let w_budget = w_rail + w_del_loss + w_port_loss + w_leak_loss + w_comp;
    assert!(w_torque > w_rail, "cam work {w_torque} J must exceed useful rail work {w_rail} J");
    assert!(
        w_del_loss > 0.0 && w_port_loss > 0.0 && w_leak_loss > 0.0 && w_comp > 0.0,
        "expected positive hydraulic losses: del {w_del_loss}, port {w_port_loss}, leak {w_leak_loss}, comp {w_comp} J"
    );
    assert!(
        rel(w_budget, w_torque) < 5e-3,
        "periodic chamber energy budget {w_budget:.4} J (rail {w_rail:.4} + del {w_del_loss:.4} + port {w_port_loss:.4} + leak {w_leak_loss:.4} + comp {w_comp:.4}) vs cam work {w_torque:.4} J"
    );
}
