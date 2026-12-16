//! A model with subassembly instances runs as the same circuit built by hand without them: three RC branches
//! (R, C) = (1 kΩ, 1 µF), (2 kΩ, 1 µF), (2 kΩ, 2 µF) on a 5 V step, v_C = 5·(1 − exp(−t/RC)). The instances, the
//! components they contain after an explode, and the hand-built circuit give the same capacitor voltages, and the
//! inner components are reached by their path ('Branch 2/C').

use crate::common::*;

const BRANCHES: [(&str, f64, f64); 3] = [("Branch 1", 1e3, 1e-6), ("Branch 2", 2e3, 1e-6), ("Branch 3", 2e3, 2e-6)];

/// The same circuit without subassemblies: resistors 'R1'..'R3' and capacitors 'C1'..'C3'.
fn by_hand() -> Project {
    let mut b = B::new("RC bank by hand", "three RC branches on a 5 V step");
    let v = b.add(
        "el_vsource",
        "V1",
        0.0,
        0.0,
        &[("wave", ch("Pulse")), ("v1", n(0.0)), ("v2", n(5.0)), ("width", n(1.0)), ("period", n(0.0))],
    );
    let g = b.add("el_ground", "GND", 0.0, 100.0, &[]);
    for (k, (_, r, c)) in BRANCHES.iter().enumerate() {
        let ri = b.add("el_resistor", &format!("R{}", k + 1), 100.0, 100.0 * k as f32, &[("r", n(*r))]);
        let ci = b.add("el_capacitor", &format!("C{}", k + 1), 200.0, 100.0 * k as f32, &[("c", n(*c))]);
        b.con(v, "p", ri, "p");
        b.con(ri, "n", ci, "p");
        b.con(ci, "n", g, "p");
    }
    b.con(v, "n", g, "p");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 10e-3;
    s.dt = 1e-5;
    s.out_dt = 1e-4;
    b.p
}

fn max_diff(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "same number of samples");
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
}

#[test]
fn subassembly_flat_matches_hand_flat() {
    let hier = demo_id("subassembly_rc_bank");
    assert_eq!(hier.components.iter().filter(|c| c.sub.is_some()).count(), 3, "three instances at the top level");
    assert_eq!(hier.subs.len(), 1, "one definition");
    let rh = run(&hier, 0);
    let rf = run(&by_hand(), 0);

    // exploding every instance gives the flat model of the same components
    let mut exploded = hier.clone();
    let ids: Vec<u32> = exploded.components.iter().filter(|c| c.sub.is_some()).map(|c| c.id).collect();
    for id in ids {
        omp::subassembly::explode(&mut exploded, id).expect("explode");
    }
    assert!(exploded.components.iter().all(|c| c.sub.is_none()));
    let re = run(&exploded, 0);

    for (k, (name, r, c)) in BRANCHES.iter().enumerate() {
        let tau = r * c;
        let vh = channel(&rh, &format!("{name}/C"), "voltage");
        let vf = channel(&rf, &format!("C{}", k + 1), "voltage");
        assert!(max_diff(&vh, &vf) < 1e-9, "{name}: instance vs hand-built differ by {}", max_diff(&vh, &vf));
        // the exploded components are named 'Branch k/C' as well
        let ve = channel(&re, &format!("{name}/C"), "voltage");
        assert!(max_diff(&vh, &ve) < 1e-9, "{name}: instance vs exploded differ by {}", max_diff(&vh, &ve));
        for (t, vc) in rh.time.iter().zip(&vh) {
            let exact = 5.0 * (1.0 - (-t / tau).exp());
            assert!((vc - exact).abs() < 0.01, "{name} t = {t}: {vc} vs {exact}");
        }
        // the resistor of the branch is reachable by path too, and carries the same current as the hand-built one
        let ih = channel(&rh, &format!("{name}/R"), "current");
        let iff = channel(&rf, &format!("R{}", k + 1), "current");
        assert!(max_diff(&ih, &iff) < 1e-12, "{name}: current differs");
    }
}
