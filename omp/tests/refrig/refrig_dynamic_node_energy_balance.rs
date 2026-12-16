//! Dynamic refrigerant loop on a thermal node: the energy the evaporator takes is the energy the node loses.
//!
//! Example `ref_cold_room` (R-134a condensing unit, 400 kJ/K room and goods at 303.15 K, walls G = 35 W/K to a
//! 303.15 K outdoor node, no door openings in the first 4 h), pull-down for 1 h with the compressor running
//! throughout. For the node, C·(T(t) − T0) = ∫(G·(T_out − T) − Q_evap) dt at every instant: the wall heat flow
//! (channel 'heat flow' of the walls, from outdoors into the room) minus the evaporator duty ('heat absorbed')
//! integrated by the trapezoid rule over the 2 s samples. The staggered loop–network exchange conserves this
//! only if the energy the node owes the refrigerant is repaid (per-exchanger debt); without it every step leaks
//! a part of Q·dt (a half-paid debt, as in the old gas coupling, grows with the number of steps).
//! Tolerance: the mismatch stays below 2e-3 of the total evaporator energy at every sample (the 2 s trapezoid
//! over the first seconds, where the duty jumps from 0 to 15 kW, accounts for the initial 10 kJ), and below 5e-4
//! at the end.

use crate::common::*;

#[test]
fn evaporator_energy_is_the_room_energy_loss() {
    let mut p = demo_id("ref_cold_room");
    crate::set_comp_fluid(&mut p, "R-134a (Tillner-Roth EOS)");
    p.study.t_end = 3600.0;
    p.study.out_dt = 2.0;
    let r = run(&p, 0);
    let (t, temp) = (&r.time, channel(&r, "RoomAndGoods", "temperature"));
    let (q, w) = (channel(&r, "UnitCooler", "heat absorbed"), channel(&r, "InsulatedWalls", "heat flow"));
    let c = 400e3;
    let (mut e_q, mut e_w) = (vec![0.0], vec![0.0]);
    for i in 1..t.len() {
        let h = t[i] - t[i - 1];
        e_q.push(e_q[i - 1] + 0.5 * (q[i] + q[i - 1]) * h);
        e_w.push(e_w[i - 1] + 0.5 * (w[i] + w[i - 1]) * h);
    }
    let total = *e_q.last().unwrap();
    assert!(total > 1.5e7, "evaporator energy only {total} J: the pull-down did not run");
    for i in 0..t.len() {
        let mismatch = c * (temp[i] - temp[0]) - (e_w[i] - e_q[i]);
        assert!(
            mismatch.abs() < 2e-3 * total,
            "t = {}: node energy change {} J vs wall gain − evaporator {} J",
            t[i],
            c * (temp[i] - temp[0]),
            e_w[i] - e_q[i]
        );
    }
    let last = t.len() - 1;
    let mismatch = c * (temp[last] - temp[0]) - (e_w[last] - e_q[last]);
    assert!(mismatch.abs() < 5e-4 * total, "end: mismatch {mismatch} J of {total} J");
}
