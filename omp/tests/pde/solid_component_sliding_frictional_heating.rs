//! End-to-end run of the `solid_sliding_frictional_heating` example (component `solid_contact_2d`,
//! Static): a pad pressed on a disc segment and dragged into full Coulomb slip; the frictional heat
//! |λτ| v is split between the bodies by the effusivity ratio and conducted across the interface by
//! a contact conductance into sinks at the outer faces.
//!
//! Expected (exact for full slip): T / N = μ = 0.4, Q = μ v N = 0.4 · 0.1 m/s · 4000 N = 160 W;
//! Blok partition f = e1 / (e1 + e2), e = √(k ρ c_p) = √(5 · 2500 · 1000) and √(50 · 7200 · 500), so
//! f = 0.20856; heat out of the two faces = Q (prototype: 14.7 + 145.3 W, imbalance 8e-14).

use omp::run::run_case;
use std::sync::atomic::AtomicBool;

#[test]
fn solid_component_sliding_frictional_heating() {
    let d = omp::demos::demos().into_iter().find(|d| d.id == "solid_sliding_frictional_heating").expect("example");
    let r = run_case(&(d.build)(), 0, &AtomicBool::new(false), &mut |_| {});
    assert!(r.error.is_none(), "{:?}\n{}", r.error, r.log.join("\n"));
    let m = |name: &str| -> f64 {
        r.metrics.iter().find(|x| x.0 == "Pad on disc" && x.1 == name).unwrap_or_else(|| panic!("metric {name}")).2
    };
    let f = 12.5e6f64.sqrt() / (12.5e6f64.sqrt() + 1.8e8f64.sqrt());
    println!(
        "T/N {:.6}, Q {:.4} W, f {:.5}, balance {:.2e}",
        m("T / N"),
        m("frictional power Q"),
        m("heat partition into body 1"),
        m("energy balance (heat out − Q) / Q")
    );
    assert!((m("T / N") - 0.4).abs() < 1e-9);
    assert!((m("normal contact force N") - 4000.0).abs() < 1e-6 * 4000.0);
    assert!((m("frictional power Q") / 160.0 - 1.0).abs() < 1e-9);
    assert!((m("heat partition into body 1") - f).abs() < 1e-12);
    assert!(m("energy balance (heat out − Q) / Q").abs() < 1e-9);
    assert!(m("max interface temperature (body 1)") > 300.0);
    let fr = r.fields.iter().find(|x| x.comp == "Pad on disc" && x.name == "temperature T").expect("temperature field");
    assert!(fr.values[0].iter().all(|v| v[0].is_finite() && v[0] >= 300.0 - 1e-9));
}
