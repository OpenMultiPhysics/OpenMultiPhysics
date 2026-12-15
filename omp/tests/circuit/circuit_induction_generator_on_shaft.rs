//! Induction machine generating on a free flywheel (example `drive_induction_generator_flywheel`): the 2.2 kW preset
//! (2 pole pairs) on a 400 V / 50 Hz grid of ideal sine sources, J = 0.5 kg·m² starting at 164.9 rad/s, 5 % above the
//! synchronous speed 2π·50/2 = 157.08 rad/s. Above synchronous speed the slip is negative: the electromagnetic torque is
//! negative (braking) and the machine feeds the grid. Checks: (1) T_e < 0 from 50 ms on (the first 50 ms are the
//! magnetizing transient of the rotor flux); (2) the speed stays above synchronous and ends within 0.1 % of it;
//! (3) the kinetic energy released equals the mechanical work taken from the shaft, ½J(ω₀² − ω²) = −∫P_mech dt (1 %);
//! (4) energy closure −∫P_mech dt = (grid energy) + ∫P_cu dt + ΔW_mag with ΔW_mag a small remainder (1 % of the work);
//! (5) the grid receives energy: 0 < grid energy < ΔKE. No quasi-steady torque-slip check, because the rotor time
//! constant (about 0.14 s) is long against the run. The grid energy is the sum of the three sources' energy delivered (negative: absorbed), integrated by the solver every step; the machine's sampled power integral differs from it by 0.8 %.

use crate::common::*;

fn trapz(t: &[f64], y: &[f64]) -> f64 {
    (1..t.len()).map(|k| 0.5 * (y[k] + y[k - 1]) * (t[k] - t[k - 1])).sum()
}

#[test]
fn induction_machine_above_synchronous_speed_generates() {
    let p = demo_id("drive_induction_generator_flywheel");
    let r = run(&p, 0);
    let (j, w0) = (0.5, 164.9);
    let w_sync = 2.0 * std::f64::consts::PI * 50.0 / 2.0;
    let te = channel(&r, "Machine", "electromagnetic torque");
    let w = channel(&r, "Flywheel", "speed");
    for (k, t) in r.time.iter().enumerate() {
        if *t > 0.05 {
            assert!(te[k] < 0.0, "t = {t}: electromagnetic torque {} N·m is not braking", te[k]);
            assert!(w[k] > w_sync - 1e-3, "t = {t}: speed {} rad/s fell below the synchronous speed {w_sync}", w[k]);
        }
    }
    assert_rel_close(*w.last().unwrap(), w_sync, 1e-3, "final speed against synchronous speed");
    let dke = 0.5 * j * (w0 * w0 - w.last().unwrap().powi(2));
    let wm = -trapz(&r.time, &channel(&r, "Machine", "mechanical power"));
    let wel = -["GridA", "GridB", "GridC"].iter().map(|g| last(&r, g, "energy delivered")).sum::<f64>();
    let cu = trapz(&r.time, &channel(&r, "Machine", "copper loss"));
    assert_rel_close(wm, dke, 0.01, "mechanical work against the kinetic energy released");
    assert!(wel > 0.0 && wel < dke, "the grid receives {wel} J of the {dke} J released");
    close(wm, wel + cu, 0.01 * wm, "mechanical work = grid energy + copper loss + magnetic energy");
}
