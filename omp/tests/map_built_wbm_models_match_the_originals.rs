//! map built wbm models match the originals.

mod common;
use common::*;

#[test]
fn map_built_wbm_models_match_the_originals() {
    // WBM examples rebuilt on the map from acoustic components give the same spectra as the
    // hardcoded WBM application models (identical geometry: exact; re-partitioned: close)
    let exact = ["cyl_rigid", "cyl_soft", "pulsating_cyl", "duct2d", "sphere_rigid", "sphere_soft", "cube_rigid", "cube_source", "pulsating_sphere", "impedance_sphere", "room", "ml_spheres"];
    let close = ["square_rigid", "two_cylinders", "sonic_crystal"];
    for id in exact.iter().chain(close.iter()) {
        let map = omp::demos::demos().into_iter().find(|d| d.id == format!("wbm_{id}")).unwrap();
        let a = run(&(map.build)(), 0);
        let b = run(&omp::demos::wbm::wbm_demo(id), 0);
        let spl = |r: &CaseResult| r.spectra.iter().filter(|s| s.name.starts_with("SPL")).map(|s| (s.name.clone(), s.data.clone())).collect::<Vec<_>>();
        let (sa, sb) = (spl(&a), spl(&b));
        assert_eq!(sa.len(), sb.len(), "{id}: microphones");
        // the WBM solve itself varies slightly between runs on ill-conditioned models (parallel
        // summation order; up to ~1.5 dB for the sonic crystal at its highest frequencies)
        let tol = if exact.contains(id) { 1e-3 } else { 2.0 };
        for (x, y) in sa.iter().zip(&sb) {
            assert_eq!(x.0, y.0, "{id}");
            for (u, v) in x.1.iter().zip(&y.1) {
                assert!((u - v).abs() <= tol, "{id} {}: {u} vs {v}", x.0);
            }
        }
    }
}
