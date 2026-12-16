//! End-to-end run of the `solid_drape_hemisphere` example (component `solid_drape`, Static): pin-
//! jointed (fishnet) kinematic draping of a woven ply over a hemisphere of radius 100 mm from the
//! pole, shear angle per node, and the [0/90]s ABD of the flat and of the most sheared element.
//!
//! Expected (prototype of the same run): the net agrees with the closed-form Chebyshev net on the
//! sphere within 0.07° where K u v ≤ 1.2; the full hemisphere is covered with a maximum shear of
//! 48.3° at the diagonals of the rim; with the thickness correction t = t0 / cos γ the most sheared
//! element is 1.505 times thicker and its in-plane coupling A12 grows from 2.8e6 to 25.1e6 N/m.
//! Asserted: Chebyshev 0.2°, coverage 1, max shear 40–55°, t ratio = 1 / cos γ within 1 %.

use omp::run::run_case;
use std::sync::atomic::AtomicBool;

#[test]
fn solid_component_drape_hemisphere() {
    let d = omp::demos::demos().into_iter().find(|d| d.id == "solid_drape_hemisphere").expect("example");
    let r = run_case(&(d.build)(), 0, &AtomicBool::new(false), &mut |_| {});
    assert!(r.error.is_none(), "{:?}\n{}", r.error, r.log.join("\n"));
    let m = |name: &str| -> f64 {
        r.metrics.iter().find(|x| x.0 == "Dome ply" && x.1 == name).unwrap_or_else(|| panic!("metric {name}")).2
    };
    let cheb = m("max |γ − γ_Chebyshev| (K u v ≤ 1.2)");
    let g = m("most sheared element: shear").to_radians();
    let tr = m("laminate thickness draped (most sheared)") / m("laminate thickness flat");
    println!(
        "Chebyshev {cheb:.3}° over {} nodes, max shear {:.2}°, t ratio {tr:.4} vs {:.4}",
        m("nodes compared with the Chebyshev net"),
        m("max shear angle"),
        1.0 / g.cos()
    );
    assert!(cheb < 0.2 && m("nodes compared with the Chebyshev net") > 100.0);
    assert!((m("covered surface fraction") - 1.0).abs() < 1e-9);
    assert!((40.0..55.0).contains(&m("max shear angle")));
    assert!((tr * g.cos() - 1.0).abs() < 0.01);
    assert!(m("A12 draped (most sheared)") > m("A12 flat"));
    let fr = r.fields.iter().find(|x| x.comp == "Dome ply" && x.name == "shear angle γ").expect("field");
    assert!(fr.values[0].iter().any(|v| v[0].is_finite()));
}
