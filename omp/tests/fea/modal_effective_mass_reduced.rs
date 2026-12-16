//! Effective modal masses of Chrono::Modal-reduced parts (Craig-Bampton): for the retained low modes of
//! the reduced cantilever example they agree with the unreduced part, and their sum never exceeds the
//! mass of the beam.

use crate::common::*;

#[test]
fn modal_effective_mass_reduced() {
    let reduced = demo_id("modal_reduction");
    let mut full = reduced.clone();
    for c in full.components.iter_mut().filter(|c| c.kind == "fe_line") {
        c.params.insert("reduce".into(), Value::Bool(false));
    }
    let rr = run(&reduced, 0);
    let rf = run(&full, 0);
    let mass = 1000.0 * 0.1 * 0.2 * 10.0;
    let n = 4.min(rr.modes.len()).min(rf.modes.len());
    assert!(n >= 4, "{} reduced / {} full modes", rr.modes.len(), rf.modes.len());
    for k in 0..n {
        assert!(
            rel(rr.modes[k].freq, rf.modes[k].freq) < 0.02,
            "mode {}: {} vs {} Hz",
            k + 1,
            rr.modes[k].freq,
            rf.modes[k].freq
        );
        for j in 0..3 {
            let (a, b) = (rr.modes[k].eff_mass[j], rf.modes[k].eff_mass[j]);
            assert!(
                (a - b).abs() < 0.02 * mass,
                "mode {} axis {j}: effective mass {a:.3} (reduced) vs {b:.3} kg (full)",
                k + 1
            );
        }
    }
    for j in 0..3 {
        let sum: f64 = rr.modes.iter().map(|m| m.eff_mass[j]).sum();
        assert!(sum <= mass * 1.0001, "axis {j}: sum of effective masses {sum:.3} > beam mass {mass}");
    }
    // the first bending modes carry their share of the mass (61.3 % per bending direction)
    let bending: f64 = rr.modes[..2].iter().map(|m| m.eff_mass[1] + m.eff_mass[2]).sum();
    assert!(bending > 0.5 * mass, "first bending modes carry {bending:.1} kg of {mass} kg");
}
