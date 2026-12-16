//! Acoustic Level component (`ac_level`) of the example `wbm_ml_transparent` (multi-level wave based model after Bergen 2010, sec. 6.3.1):
//! a rigid cylinder (radius 0.5 m, level 1) and an acoustically transparent disc (radius 0.4 m at x = 1.5 m, level 2) under a plane wave of
//! 1 Pa at 30° to the x axis (c = 340 m/s, ρ = 1.225 kg/m³). A transparent level must not disturb the field, so the pressure at any point
//! outside the cylinder is the exact series solution of scattering by a rigid circular cylinder (Morse and Ingard, Theoretical Acoustics,
//! ch. 8; evaluated here by the library's closed form `wbm::analytic::pressure`), including the probe at the centre of the transparent
//! disc. The sweep covers 20 … 900 Hz in six lines (ka = 0.2 … 8.3); SPL = 20 log10(|p| / √2 / 20 µPa) at (1.5, 0, 0) and (−1, 0.5, 0).
//! Tolerance 0.1 dB (1.2 % of the pressure): the library's own test of this model accepts 1e-3 relative error at 400 Hz; the larger value
//! allows for the highest sweep line, where the truncation of the expansions is coarser.

use crate::common::*;
use wbm::geom::V3;

#[test]
fn transparent_level_leaves_the_rigid_cylinder_field_unchanged() {
    let p = demo_id("wbm_ml_transparent");
    let model = wbm::examples::by_id("ml_transparent").expect("library example");
    let an = model.analytic.as_ref().expect("exact solution");
    let probes = [V3::xy(1.5, 0.0), V3::xy(-1.0, 0.5)];

    // the map must contain the level (the component under test)
    assert!(p.components.iter().any(|c| c.kind == "ac_level"), "the example has an Acoustic Level");
    let r = run(&p, 0);
    let spectra: Vec<_> = r.spectra.iter().filter(|s| s.name.starts_with("SPL at (")).collect();
    assert_eq!(
        spectra.len(),
        probes.len(),
        "spectra {:?}",
        r.spectra.iter().map(|s| s.name.clone()).collect::<Vec<_>>()
    );
    for (s, x) in spectra.iter().zip(probes) {
        assert_eq!(s.freq.len(), 6, "six sweep lines");
        for (f, got) in s.freq.iter().zip(&s.data) {
            let k = 2.0 * std::f64::consts::PI * f / model.fluid.c;
            let pe = wbm::analytic::pressure(an, x, k, model.fluid.rho, model.fluid.c, model.incident.as_ref())
                .expect("probe outside the cylinder");
            let exact = wbm::solver::spl(pe);
            assert!(
                (got - exact).abs() < 0.1,
                "probe ({}, {}), {f:.0} Hz: SPL {got:.3} dB vs exact {exact:.3} dB",
                x.x,
                x.y
            );
        }
    }
}
