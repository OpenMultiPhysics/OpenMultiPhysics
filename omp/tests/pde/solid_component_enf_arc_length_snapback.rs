//! End-to-end run of the `solid_enf_arc_length_snapback` example (component `solid_cohesive_2d`,
//! Static, path control "Arc length (dissipation)"): an end-notched flexure specimen (span 2L =
//! 100 mm, a0 = 25 mm, h = 1.5 mm per arm, G_IIc = 1000 J/m²) whose unstable mode-II growth
//! (a0 / (L/2) = 0.5 < 0.7) snaps back, which displacement control cannot follow.
//!
//! Expected (beam theory: C = (2 L³ + 3 a³) / (8 E11 b h³), G_II = 9 a² P² / (16 E11 b² h³);
//! prototype of the same run): the path turns back (δ falls 3.4 % after the peak); on the
//! propagation branch δ(P) stays within 2.5 % of δ_LEFM(P) while a ≤ 0.8 L; the dissipated energy
//! 0.440 J exceeds G_c b Δa = 0.403 J by the energy still held in the process zone (9 %); the peak
//! is 13 % below beam theory (shear compliance and the process zone ahead of the tip).
//! Asserted: snap-back depth > 1 %, branch < 4 %, 1 ≤ D / (G_c b Δa) < 1.15.

use omp::run::run_case;
use std::sync::atomic::AtomicBool;

#[test]
fn solid_component_enf_arc_length_snapback() {
    let d = omp::demos::demos().into_iter().find(|d| d.id == "solid_enf_arc_length_snapback").expect("example");
    let r = run_case(&(d.build)(), 0, &AtomicBool::new(false), &mut |_| {});
    assert!(r.error.is_none(), "{:?}\n{}", r.error, r.log.join("\n"));
    let m = |name: &str| -> f64 {
        r.metrics.iter().find(|x| x.0 == "ENF specimen" && x.1 == name).unwrap_or_else(|| panic!("metric {name}")).2
    };
    let snap = m("snap-back depth (δ_peak − min δ after the peak) / δ_peak");
    let branch = m("propagation branch: max |δ / δ_LEFM(P) − 1|");
    let ratio = m("dissipated energy") / m("G_c b Δa");
    println!("snap-back {snap:.4}, branch {branch:.4}, D / (G b Δa) {ratio:.4}, peak {:.1} N", m("peak load"));
    assert!(snap > 0.01, "no snap-back followed");
    assert!(branch < 0.04);
    assert!((1.0..1.15).contains(&ratio));
    let ld = r.curves.iter().find(|c| c.name == "load-displacement (arc length)").expect("curve");
    assert!(ld.x.windows(2).any(|w| w[1] < w[0]), "δ never decreases");
}
