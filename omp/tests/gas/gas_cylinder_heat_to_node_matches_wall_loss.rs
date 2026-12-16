//! Cylinder wall heat through the heat interface (example `gas_engine_cooling`): a fired single-cylinder engine (Woschni
//! wall heat transfer, Wiebe combustion, 3000 rpm) hands its wall heat loss to the thermal node of the liner and head.
//!
//! Setup: the coolant path is cut (the conduction from the liner to the jacket is set to 10⁻⁹ W/K), so the liner node
//! of C = 8 J/K is a closed heat sink of the cylinder: C·(T_end − T_0) = ∫ Q_wall dt over the run, where Q_wall is the
//! cylinder channel 'wall heat loss (step mean)' (the mean over each 20 μs step, so the sum of Q·dt over the steps is
//! exact). Ten cycles (0.4 s) are run with an output at every step.
//!
//! * Energy: the heat the node gained equals the heat the gas lost, to 0.5 % (the coupling pays back what the node
//!   still owes the gas, so at most one step of exchange, about 0.1 J of 40 J, is outstanding at the end).
//! * Direction: the gas loses heat in every cycle (the integral over every cycle is positive) while the liner is colder
//!   than the mean gas, and the liner temperature rises in every cycle; cycle by cycle the liner gains the cylinder's
//!   loss of that cycle to 5 % (a cycle boundary can leave a few steps of exchange outstanding).

use crate::common::*;

#[test]
fn cylinder_wall_loss_is_the_heat_gained_by_the_liner_node() {
    let mut p = demo_id("gas_engine_cooling");
    set_attr(&mut p, "th_conduction", "g", n(1e-9));
    p.study.t_end = 0.4;
    p.study.out_dt = p.study.dt;
    let dt = p.study.dt;
    let r = run(&p, 0);
    let q = channel(&r, "Cylinder", "wall heat loss (step mean)");
    let tw = channel(&r, "LinerAndHead", "temperature");
    let t = &r.time;
    assert!(t.len() > 15000, "{} samples", t.len());
    let c = 8.0;
    let q_gas: f64 = q.iter().skip(1).map(|x| x * dt).sum();
    let q_node = c * (tw[tw.len() - 1] - tw[0]);
    assert!(q_gas > 20.0, "the cylinder lost only {q_gas} J in 10 cycles");
    assert!(
        rel(q_node, q_gas) < 5e-3,
        "node gained {q_node} J (C ΔT, ΔT = {} K), cylinder wall loss integrates to {q_gas} J",
        tw[tw.len() - 1] - tw[0]
    );

    // direction and cycle by cycle: the heat of each cycle (0.04 s) is positive and the liner warms
    let per_cycle = (0.04 / dt).round() as usize;
    let mut prev_t = tw[0];
    for k in 0..10 {
        let (a, b) = (k * per_cycle + 1, ((k + 1) * per_cycle).min(q.len() - 1));
        let heat: f64 = q[a..=b].iter().map(|x| x * dt).sum();
        let dt_w = tw[b] - prev_t;
        prev_t = tw[b];
        assert!(heat > 0.0 && dt_w > 0.0, "cycle {k}: gas heat loss {heat} J, liner temperature change {dt_w} K");
        assert!(rel(c * dt_w, heat) < 0.05, "cycle {k}: liner gained {} J vs cylinder loss {heat} J", c * dt_w);
    }
}
