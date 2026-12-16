//! Flow split of the 3-way, 4-way and thermostat valves (example `hyd_valve_characteristics_3way_4way_thermostat`, cases
//! Linear / Equal percentage / Quick opening): water at 20 °C from a 2 bar supply to a 1 bar drain, Kvs = 5 m³/h.
//!
//! References (valve sizing, IEC-style Kv definition and the textbook opening characteristics):
//! * A valve edge of flow coefficient Kv passes Q = Kv √(Δp[bar]·1000/ρ) (m³/h); with Q in m³/s this is
//!   Δp = 1.296·10⁹·ρ·(Q/Kv)². Kv = Kvs·char(x), char = x (linear), (50^x − 1)/49 (equal percentage, rangeability 50),
//!   √x (quick opening).
//! * 3-way valve at stem position x = 0.25: the path common–a is open with 1 − x and common–b with x, both edges see
//!   the full supply-to-drain drop. For the linear characteristic the two flows add up to the flow of the fully open
//!   valve (1 − x + x = 1) and split 3 : 1.
//! * 4-way valve at spool position 0.5: P–A and B–T are open (Kv = Kvs·char(0.5)), the load orifice (d = 10 mm,
//!   C_d = 0.65, Δp = ρ Q²/(2 (C_d A)²)) sits between A and B, so the three resistances are in series and carry the
//!   same flow, which leaves port A and returns at port B.
//! * Thermostat at half opening (supply at 55 °C, ρ = 985.7 kg/m³, opening range 50 … 60 °C): radiator and bypass edges
//!   are open with 0.5 and 1 − 0.5, i.e. equal flows of Q(Kv(0.5), 1 bar, ρ(55 °C)).
//! * Regularization near zero flow uses a pressure-drop scale Δp_reg = 0.01 Pa (`k1 = √(1000·c·Δp_reg)`), giving a
//!   Kv-independent offset of only ½√(Δp_reg/Δp) ≈ 0.016 % at 1 bar, so flows match the ideal IEC Kv law directly to
//!   0.2 % across all three characteristics (including small-Kv equal-percentage edges).
//! * Mass balance: the supply delivers the sum of the flows of all valves (0.2 %).

use crate::common::*;

const RHO_20: f64 = 998.2;
const RHO_55: f64 = 985.7;
const DP: f64 = 1.0e5;
const KVS: f64 = 5.0;

fn rel_char(name: &str, x: f64) -> f64 {
    match name {
        "Equal percentage" => (50f64.powf(x) - 1.0) / 49.0,
        "Quick opening" => x.sqrt(),
        _ => x,
    }
}

/// Ideal quadratic flow [L/min] through series resistances Δp = ρ·(Σ c_i)·Q² at density `rho` [kg/m³].
fn series_flow(cs: &[f64], rho: f64) -> f64 {
    let c: f64 = cs.iter().sum();
    (DP / (rho * c)).sqrt() * 60000.0
}

fn c_valve(kv: f64) -> f64 {
    1.296e9 / (kv * kv)
}

#[test]
fn three_way_four_way_and_thermostat_split_the_flow_by_their_characteristic() {
    let p = demo_id("hyd_valve_characteristics_3way_4way_thermostat");
    let area = std::f64::consts::PI / 4.0 * 0.01_f64.powi(2);
    let c_orifice = 1.0 / (2.0 * 0.65_f64.powi(2) * area * area);
    for (case, name) in ["Linear", "Equal percentage", "Quick opening"].into_iter().enumerate() {
        let r = run(&p, case);
        let kv = |x: f64| KVS * rel_char(name, x);
        // 2-way valve at x = 0.5
        let q2 = last(&r, "Valve2way", "flow");
        let q2_ref = series_flow(&[c_valve(kv(0.5))], RHO_20);
        assert!(rel(q2, q2_ref) < 2e-3, "{name}: 2-way flow {q2} L/min vs ideal IEC {q2_ref} L/min");
        assert!(
            rel(last(&r, "Valve2way", "Kv"), kv(0.5)) < 1e-9,
            "{name}: Kv {} vs {}",
            last(&r, "Valve2way", "Kv"),
            kv(0.5)
        );
        // 3-way valve at x = 0.25: common-a with 1 - x, common-b with x
        let (qa, qb) = (last(&r, "Valve3way", "flow common-a"), last(&r, "Valve3way", "flow common-b"));
        let (qa_ref, qb_ref) = (series_flow(&[c_valve(kv(0.75))], RHO_20), series_flow(&[c_valve(kv(0.25))], RHO_20));
        assert!(rel(qa, qa_ref) < 2e-3, "{name}: 3-way flow common-a {qa} L/min vs ideal IEC {qa_ref} L/min");
        assert!(rel(qb, qb_ref) < 2e-3, "{name}: 3-way flow common-b {qb} L/min vs ideal IEC {qb_ref} L/min");
        if name == "Linear" {
            // the stem moves flow from one path to the other: the sum is the flow of the open valve, the split is 3 : 1
            let full = series_flow(&[c_valve(KVS)], RHO_20);
            assert!(rel(qa + qb, full) < 2e-3, "linear 3-way: {} L/min vs the fully open valve {full} L/min", qa + qb);
            assert!(rel(qa / qb, 3.0) < 2e-3, "linear 3-way split {} vs 3", qa / qb);
        }
        // 4-way valve at 0.5: P-A, load, B-T in series
        let q4_ref = series_flow(&[c_valve(kv(0.5)), c_orifice, c_valve(kv(0.5))], RHO_20);
        let (qpa, qpb, qp) = (
            last(&r, "Valve4way", "flow to port A"),
            last(&r, "Valve4way", "flow to port B"),
            last(&r, "Valve4way", "flow from P"),
        );
        let q_load = last(&r, "Load", "flow");
        assert!(
            rel(q_load, q4_ref) < 2e-3,
            "{name}: 4-way load flow {q_load} L/min vs series resistance {q4_ref} L/min"
        );
        assert!(
            rel(qpa, q_load) < 2e-3 && rel(-qpb, q_load) < 2e-3 && rel(qp, q_load) < 2e-3,
            "{name}: ports A {qpa}, B {qpb}, P {qp} vs load {q_load} L/min (a series loop)"
        );
        // thermostat at half opening (55 °C hot water)
        let q_therm_ref = series_flow(&[c_valve(kv(0.5))], RHO_55);
        let (qr, qby) = (last(&r, "Thermostat", "flow to radiator"), last(&r, "Thermostat", "flow bypass"));
        assert!(
            (last(&r, "Thermostat", "opening") - 0.5).abs() < 1e-3,
            "{name}: thermostat opening {}",
            last(&r, "Thermostat", "opening")
        );
        assert!(
            rel(qr, q_therm_ref) < 2e-3 && rel(qby, q_therm_ref) < 2e-3,
            "{name}: thermostat flows {qr} / {qby} L/min vs {q_therm_ref} L/min"
        );
        // mass balance of the supply
        let supply = last(&r, "Supply", "flow into the network");
        assert!(
            rel(supply, q2 + qa + qb + qp) < 2e-3,
            "{name}: supply {supply} L/min vs the sum of the valves {} L/min",
            q2 + qa + qb + qp
        );
    }
}
