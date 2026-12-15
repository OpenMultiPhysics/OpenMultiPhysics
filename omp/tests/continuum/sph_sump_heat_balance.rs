//! Closed liquid sump with a heated (or cooled) body: heat lost by the body = internal energy
//! gained by the liquid.
//!
//! Source: first law for an adiabatic closed system. Example `sph_sump_heat_balance`: a block of heat
//! capacity `C = 70 J/K` at `T_b0 = 333.15 K` in a liquid-metal sump (Ga-In-Sn, `c_p = 365 J/(kg K)`,
//! open-literature value) of mass `M = 0.1852 kg` (`M c_p = 67.6 J/K`) at `T_f0 = 293.15 K`, adiabatic walls,
//! no flow. Then at all times
//!   `C (T_b0 - T_b) = integral of Q dt = M c_p (T_f,mean - T_f0)`
//! and in the limit `T_b = T_f = T_eq = (C T_b0 + M c_p T_f0) / (C + M c_p) = 313.50 K`.
//! The case is repeated with a cold block (`T_b0 = 253.15 K`, `T_eq = 272.80 K`): the heat flows the
//! other way, `Q < 0`.
//!
//! Tolerances: the plan value of 3 % is met with margin. The heat integral uses the step-averaged `Q`
//! of the channel (exact accounting, 2 %); the liquid energy is taken from four probes of the almost
//! uniform final field (spread below 0.1 K of the 20 K rise, Shepard sampling), 2 %; the final
//! temperatures differ from `T_eq` by the remaining relaxation, below 0.2 K of the 40 K step (0.5 %).

use crate::common::*;

const CP: f64 = 365.0;
const T_F0: f64 = 293.15;

fn run_sump(t_block0: f64) -> (Project, CaseResult) {
    let mut p = demo_id("sph_sump_heat_balance");
    let cap = p.components.iter_mut().find(|c| c.name == "Block heat capacity").expect("Block heat capacity");
    cap.params.insert("T0".into(), n(t_block0));
    let r = run(&p, 0);
    (p, r)
}

fn num_param(p: &Project, comp: &str, key: &str) -> f64 {
    match p.components.iter().find(|c| c.name == comp).and_then(|c| c.params.get(key)) {
        Some(Value::Num(x)) => *x,
        other => panic!("{comp}.{key} is {other:?}, expected a number"),
    }
}

#[test]
fn sph_sump_heat_lost_by_body_equals_liquid_energy_gain() {
    for t_block0 in [333.15_f64, 253.15] {
        let (p, r) = run_sump(t_block0);
        let label = format!("T_b0 = {t_block0} K");
        let c = num_param(&p, "Block heat capacity", "c");
        let mass = last(&r, "Sump", "liquid mass");
        let mcp = mass * CP;
        let dt_sign = (t_block0 - T_F0).signum();

        // Heat lost by the body: C (T_b0 - T_b).
        let tb = channel(&r, "Block heat capacity", "temperature");
        let e_body = c * (t_block0 - tb.last().unwrap());

        // Heat received by the liquid: step-averaged Q integrated over the run (flow direction as expected).
        let q = channel(&r, "Hot block FSI", "heat transfer to fluid");
        let e_q: f64 = (1..q.len()).map(|i| q[i] * (r.time[i] - r.time[i - 1])).sum();
        assert!(q.iter().all(|x| x * dt_sign >= -1e-9), "{label}: heat must flow from the hotter to the colder side");
        assert!(
            rel(e_q, e_body) < 0.02,
            "{label}: integral of Q = {e_q:.2} J vs C (T_b0 - T_b) = {e_body:.2} J"
        );

        // Internal energy gained by the liquid: M c_p (mean probe temperature - T_f0).
        let probes: Vec<f64> = (1..=4)
            .map(|k| {
                let name = format!("Probe {k}");
                assert!(last(&r, &name, "fill fraction φ") > 0.9, "{label}: {name} outside the liquid");
                last(&r, &name, "temperature")
            })
            .collect();
        let t_mean = probes.iter().sum::<f64>() / 4.0;
        let e_fluid = mcp * (t_mean - T_F0);
        assert!(
            rel(e_fluid, e_body) < 0.02,
            "{label}: liquid energy gain {e_fluid:.2} J vs heat lost by the body {e_body:.2} J"
        );

        // Equilibrium: the common final temperature of body and liquid.
        let t_eq = (c * t_block0 + mcp * T_F0) / (c + mcp);
        for (name, tv) in std::iter::once(("block", *tb.last().unwrap())).chain(probes.iter().map(|v| ("probe", *v))) {
            assert!((tv - t_eq).abs() < 0.2, "{label}: {name} at {tv:.3} K vs equilibrium {t_eq:.3} K");
        }
    }
}
