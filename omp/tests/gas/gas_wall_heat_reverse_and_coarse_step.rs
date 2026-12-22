//! Gas ↔ thermal network coupling through the heat interface of a gas volume and an unfuelled combustor, in both
//! heat-flow directions and at two fixed step sizes.
//!
//! Setup: a closed, otherwise adiabatic vessel (10 L, 20 bar, frozen air; the combustor is unfuelled) exchanges heat
//! h·A·(T_w − T) with A = 0.05 m², h·A = 2.5 W/K with a Thermal Mass C = 100 J/K. The isolated pair conserves energy:
//!     m e(T_g) + C T_w = m e(T_g0) + C T_w0 .
//! Checks, for each vessel kind (`gas_volume`, `gas_combustor`), direction (hot gas 600 K / cold node 300 K and
//! cold gas 300 K / hot node 900 K) and fixed step (dt = 0.025 s and 8 dt = 0.2 s):
//! * initial gas mass matches ideal gas law m = p0·V/(R·T_g0) to 10⁻⁹;
//! * at every output the heat the gas gained, m (e(T_g) − e(T_g0)), is the heat the node lost, C (T_w0 − T_w); the bound
//!   is 10⁻³ of the total heat exchanged at dt and 2·10⁻³ at 8 dt (the exchange is made once per step with the
//!   conductance of the step; what the node still owes the gas is paid in the next step, so at most one step of
//!   exchange h·A·ΔT·dt ≈ 0.2 J … 2 J of the 8 … 17 kJ is outstanding);
//! * the combustor's channel 'wall heat flow' (heat into the gas) has the sign of T_w − T_g and the size h·A·(T_w − T_g)
//!   at the start (10 %);
//! * the common final temperature of the energy balance (time constants 18 s (hot gas) and 25 s (hot node), 200 s run,
//!   0.3 %), with both parts settled to 0.5 K;
//! * the coarse step reproduces the fine one: gas and node temperatures of the two runs differ by less than 2 % of the
//!   initial temperature difference at every common output (first-order coupling lag).

use crate::common::*;
use omp::model::SteppingMode;

const V: f64 = 0.01;
const P0: f64 = 2.0e6;
const C: f64 = 100.0;
const HA: f64 = 2.5;
/// `(kind, key, option)` rows of the unfuelled combustor; `run_case` passes exactly these to the model.
const COMBUSTOR_FROZEN: (&str, &str, &str) = ("gas_combustor", "chem", "None (frozen)");
const COMBUSTOR_WALL: (&str, &str, &str) = ("gas_combustor", "wall", "Heat transfer (h·A)");

struct Out {
    time: Vec<f64>,
    mass0: f64,
    tg: Vec<f64>,
    tw: Vec<f64>,
    q_wall: Option<Vec<f64>>,
}

fn run_case(kind: &str, tg0: f64, tw0: f64, dt: f64) -> Out {
    let mut b = B::new("wall heat in both directions", "");
    let vessel = if kind == "gas_volume" {
        b.add(
            "gas_volume",
            "Vessel",
            0.0,
            0.0,
            &[
                ("v", n(V)),
                ("p0", n(P0)),
                ("T0", n(tg0)),
                ("wall", ch("Heat transfer (h·A)")),
                ("h_wall", n(HA / 0.05)),
                ("a_wall", n(0.05)),
                ("T_wall", n(999.0)),
            ],
        )
    } else {
        b.add(
            COMBUSTOR_FROZEN.0,
            "Vessel",
            0.0,
            0.0,
            &[
                ("v", n(V)),
                ("p0", n(P0)),
                ("T0", n(tg0)),
                (COMBUSTOR_FROZEN.1, ch(COMBUSTOR_FROZEN.2)),
                ("fuel_flow", f(FnSpec::Const { v: 0.0 })),
                (COMBUSTOR_WALL.1, ch(COMBUSTOR_WALL.2)),
                ("h_wall", n(HA / 0.05)),
                ("a_wall", n(0.05)),
                ("T_wall", n(999.0)),
            ],
        )
    };
    let wall = b.add("th_mass", "Wall", 200.0, 0.0, &[("c", n(C)), ("T0", n(tw0))]);
    b.con(vessel, "heat", wall, "node");
    b.add("gas_setup", "GasSetup", 0.0, 200.0, &[("species_out", Value::Text(String::new()))]);
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 200.0;
    s.dt = dt;
    s.out_dt = 1.0;
    s.substeps.mode = SteppingMode::Fixed;
    let r = run(&b.p, 0);
    Out {
        time: r.time.clone(),
        mass0: channel(&r, "Vessel", "mass")[0],
        tg: channel(&r, "Vessel", "temperature"),
        tw: channel(&r, "Wall", "temperature"),
        q_wall: if kind == "gas_combustor" { Some(channel(&r, "Vessel", "wall heat flow")) } else { None },
    }
}

fn check(kind: &str, tg0: f64, tw0: f64, dt: f64, mech: &omp::gas::thermo::Mech, label: &str) -> Out {
    let o = run_case(kind, tg0, tw0, dt);
    let mix = mech.mix(&mech.y_of_x("O2:1, N2:3.76").unwrap());
    let m = P0 * V / (mix.r * tg0);
    assert!(rel(o.mass0, m) < 1e-9, "{label}: initial mass {} kg vs ideal gas {m} kg", o.mass0);
    // heat the gas gained against the heat the node lost
    let q_total = (m * (mix.e(tg0) - mix.e(*o.tg.last().unwrap()))).abs();
    assert!(q_total > 5e3, "{label}: only {q_total} J exchanged");
    let tol = (if dt > 0.1 { 2e-3 } else { 1e-3 }) * q_total;
    for k in 1..o.time.len() {
        let q_gas = m * (mix.e(o.tg[k]) - mix.e(tg0));
        let q_node = C * (tw0 - o.tw[k]);
        assert!(
            (q_gas - q_node).abs() < tol,
            "{label}, t = {}: gas gained {q_gas} J, node lost {q_node} J (bound {tol} J)",
            o.time[k]
        );
    }
    // direction and size of the wall heat flow of the combustor at the start
    if let Some(q) = &o.q_wall {
        let q_ref = HA * (tw0 - tg0);
        assert!(
            q[1] * q_ref > 0.0 && rel(q[1], q_ref) < 0.1,
            "{label}: wall heat flow {} W vs h A (T_w − T_g) = {q_ref} W",
            q[1]
        );
    }
    // common final temperature of the energy balance
    let total = m * mix.e(tg0) + C * tw0;
    let (mut lo, mut hi) = (tg0.min(tw0), tg0.max(tw0));
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if m * mix.e(mid) + C * mid > total { hi = mid } else { lo = mid }
    }
    let tf = 0.5 * (lo + hi);
    let (tgf, twf) = (*o.tg.last().unwrap(), *o.tw.last().unwrap());
    assert!(
        rel(tgf, tf) < 3e-3 && rel(twf, tf) < 3e-3,
        "{label}: final T gas {tgf} K, node {twf} K vs energy balance {tf} K"
    );
    assert!((tgf - twf).abs() < 0.5, "{label}: not settled: {tgf} / {twf} K");
    o
}

#[test]
fn wall_heat_balances_in_both_directions_and_at_a_coarse_step() {
    let mech = omp::gas::thermo::load("gri30.yaml", "").unwrap();
    for kind in ["gas_volume", "gas_combustor"] {
        // hot gas / cold node and the mirrored case: cold gas / hot node
        for (tg0, tw0, dir) in [(600.0, 300.0, "gas hotter"), (300.0, 900.0, "node hotter")] {
            let fine = check(kind, tg0, tw0, 0.025, &mech, &format!("{kind}, {dir}, dt = 0.025 s"));
            let coarse = check(kind, tg0, tw0, 0.2, &mech, &format!("{kind}, {dir}, dt = 0.2 s"));
            assert_eq!(fine.time.len(), coarse.time.len(), "{kind}: output counts");
            let d0 = (tw0 - tg0).abs();
            for k in 0..fine.time.len() {
                assert!(
                    (fine.tg[k] - coarse.tg[k]).abs() < 0.02 * d0,
                    "{kind}, {dir}, t = {}: gas {} K (dt) vs {} K (8 dt)",
                    fine.time[k],
                    fine.tg[k],
                    coarse.tg[k]
                );
                assert!(
                    (fine.tw[k] - coarse.tw[k]).abs() < 0.02 * d0,
                    "{kind}, {dir}, t = {}: node {} K (dt) vs {} K (8 dt)",
                    fine.time[k],
                    fine.tw[k],
                    coarse.tw[k]
                );
            }
        }
    }
}
