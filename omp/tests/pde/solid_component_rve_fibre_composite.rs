//! End-to-end run of the `solid_rve_fibre_composite` example (component `solid_rve`, Static): a
//! glass/epoxy square fibre array (v_f = 0.5) on a 20³ voxel cell, periodic voxel finite-element
//! homogenization of the stiffness (six load cases) and the conductivity (three), one material per
//! voxel.
//!
//! Expected (prototype of the same run; voxel v_f = 0.520): E1 within 0.06 % of the rule of
//! mixtures (exact for aligned fibres up to the Poisson mismatch), k11 equal to the rule of mixtures
//! (parallel conduction, exact), E2 +4.8 % over Halpin-Tsai (ξ = 2, an estimate) and k22 +1.2 % over
//! Rayleigh's square-array formula; transverse isotropy C22 = C33, C55 = C66. Asserted: E1 0.5 %,
//! k11 1e-9, E2 8 %, k22 3 %, symmetry 1e-9.

use omp::run::run_case;
use std::sync::atomic::AtomicBool;

#[test]
fn solid_component_rve_fibre_composite() {
    let d = omp::demos::demos().into_iter().find(|d| d.id == "solid_rve_fibre_composite").expect("example");
    let r = run_case(&(d.build)(), 0, &AtomicBool::new(false), &mut |_| {});
    assert!(r.error.is_none(), "{:?}\n{}", r.error, r.log.join("\n"));
    let m = |name: &str| -> f64 {
        r.metrics.iter().find(|x| x.0 == "Glass-epoxy RVE" && x.1 == name).unwrap_or_else(|| panic!("metric {name}")).2
    };
    let (d1, d2, dk) = (
        m("E1 deviation from the rule of mixtures"),
        m("E2 deviation from Halpin-Tsai"),
        m("k22 deviation from Rayleigh"),
    );
    println!("v_f {:.3}: E1 {d1:+.2e}, E2 {d2:+.3}, k22 {dk:+.3}", m("volume fraction (voxels)"));
    assert!(d1.abs() < 5e-3 && d2.abs() < 0.08 && dk.abs() < 0.03);
    assert!((m("k11") / m("k11 rule of mixtures") - 1.0).abs() < 1e-9);
    assert!((m("C22") / m("C33") - 1.0).abs() < 1e-9 && (m("C55") / m("C66") - 1.0).abs() < 1e-9);
    assert!(r.fields.iter().any(|x| x.comp == "Glass-epoxy RVE" && x.name == "inclusion phase (mid section)"));
}
