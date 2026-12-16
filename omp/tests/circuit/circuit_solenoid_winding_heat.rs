//! Solenoid coil heat (example `drive_solenoid_heat`): 12 V on a 4 Ω coil (α = 0.00393 /K) whose heat interface is wired
//! to a 10 J/K thermal mass leaking through 2 K/W into a 25 °C ambient; the plunger is pulled onto its stop and held, so the
//! supply feeds only the coil. (1) The coil resistance follows the node temperature, R = R₀·(1 + α·(T − 25 °C)), and the
//! copper loss is V²/R at the end of the run, when the plunger is at rest (1 %). (2) Energy: the supply delivers the
//! heat stored in the node C·ΔT plus the heat passed to the ambient (1 %; the small difference is the energy of the plunger
//! hitting the stop and the magnetic energy). (3) The coil is warmer than the ambient and below the steady state
//! ΔT∞ = 58.5 K that solves ΔT·(1 + α·ΔT) = V²·R_th/R₀ (time constant C·R_th = 20 s, so after 40 s about 90 % of it).
//! The node temperature equals the solenoid's own temperature channel.

use crate::common::*;

#[test]
fn solenoid_coil_heats_its_node_and_raises_its_resistance() {
    let p = demo_id("drive_solenoid_heat");
    let r = run(&p, 0);
    let (v, r0, alpha, c_th, r_th) = (12.0, 4.0, 0.00393, 10.0, 2.0);
    let t_k = last(&r, "Coil", "temperature");
    let t_c = t_k - 273.15;
    close(last(&r, "Solenoid", "temperature"), t_c, 1e-3, "solenoid temperature against the node");
    let r_t = r0 * (1.0 + alpha * (t_c - 25.0));
    assert_rel_close(last(&r, "Solenoid", "coil resistance"), r_t, 1e-4, "coil resistance R₀·(1 + α·ΔT)");
    assert_rel_close(last(&r, "Solenoid", "copper loss"), v * v / r_t, 0.01, "copper loss V²/R(T)");
    // energy
    let stored = c_th * (t_k - 298.15);
    let passed = last(&r, "Rth", "heat transferred");
    assert_rel_close(
        stored + passed,
        last(&r, "Supply", "energy delivered"),
        0.01,
        "node energy + heat to the ambient = supply energy",
    );
    // against the steady state
    let dt_inf = (-1.0 + (1.0 + 4.0 * alpha * v * v * r_th / r0).sqrt()) / (2.0 * alpha);
    let dt = t_k - 298.15;
    assert!(dt > 0.8 * dt_inf && dt < dt_inf, "ΔT = {dt} K against the steady state {dt_inf} K");
}
