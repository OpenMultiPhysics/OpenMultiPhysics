//! End-to-end run of the `solid_ring_cyclic_modes` example (component `solid_elastic_2d`, Modal):
//! one 30° sector of a thin ring with cyclic-symmetry constraints, solved for every harmonic index
//! k = 0..6, mode shapes expanded to the sector as Fields frames.
//!
//! Expected (thin-ring in-plane bending f_k = f_1 k (k² − 1) / √(k² + 1), Rao 2007, Eq. 13.15;
//! prototype of the same run): k = 2 at 703.8 Hz (−0.39 %), k = 3 −1.2 % (the ring is not thin
//! enough for the higher harmonics: shear and rotary inertia lower them by up to 5 % at k = 6).
//! k = 0 and 1 contain the rigid rotation and translations (≈ 0 Hz). Asserted: k = 2 within 1 %,
//! k = 3 within 2 %, rigid modes below 1 Hz, 7 × 4 mode-shape frames.

use omp::run::run_case;
use std::sync::atomic::AtomicBool;

#[test]
fn solid_component_ring_cyclic_modes() {
    let d = omp::demos::demos().into_iter().find(|d| d.id == "solid_ring_cyclic_modes").expect("example");
    let r = run_case(&(d.build)(), 0, &AtomicBool::new(false), &mut |_| {});
    assert!(r.error.is_none(), "{:?}\n{}", r.error, r.log.join("\n"));
    let m = |name: &str| -> f64 {
        r.metrics.iter().find(|x| x.0 == "Ring sector" && x.1 == name).unwrap_or_else(|| panic!("metric {name}")).2
    };
    let (d2, d3) = (m("deviation from ring theory k=2"), m("deviation from ring theory k=3"));
    println!("k=2 {:.2} Hz ({d2:+.4}), k=3 {:.2} Hz ({d3:+.4})", m("f k=2 mode 1"), m("f k=3 mode 1"));
    assert!(d2.abs() < 0.01 && d3.abs() < 0.02);
    assert!(m("f k=0 mode 1").abs() < 1.0 && m("f k=1 mode 1").abs() < 1.0);
    let fr = r.fields.iter().find(|x| x.comp == "Ring sector" && x.name == "mode shape |u|").expect("mode shapes");
    assert_eq!(fr.values.len(), 7 * 4);
    assert!(fr.values.iter().flatten().all(|v| v[0].is_finite()));
}
