//! map built wbm models match the originals.

use crate::common::*;

#[test]
fn map_built_wbm_models_match_the_originals() {
    // WBM examples rebuilt on the map from acoustic components give the same spectra as the
    // hardcoded WBM application models (identical analytical geometry: exact; polygon/sector/
    // auto-partitioned geometry with deterministic Hertel-Mehlhorn merging: tight).
    // The originals have the exact solutions named in the example titles, so matching them keeps those references.
    let exact = [
        "cyl_rigid",
        "cyl_soft",
        "pulsating_cyl",
        "duct2d",
        "sphere_rigid",
        "sphere_soft",
        "cube_rigid",
        "cube_source",
        "pulsating_sphere",
        "impedance_sphere",
        "room",
        "ml_spheres",
    ];
    let same = [
        // polygon obstacles with sector or deterministic automatic partitions, cavities of blocks and polygon outlines
        "square_rigid",
        "two_cylinders",
        "sonic_crystal",
        "barrier",
        "resonator2d",
        "c_shape",
        "bassreflex",
        "car2d",
        "cavity3d",
        "two_rooms",
        // multi-level models and semi-unbounded models with a baffle
        "ml_transparent",
        "ml_crystal",
        "ml_squares",
        "piston_baffle",
        "hemisphere_baffle",
        "slit_baffle",
        "outdoor_barrier",
        // hybrid FE-WB models
        "cats_eye",
        "fe_sphere",
        "fe_monopole",
    ];
    for id in exact.iter().chain(same.iter()) {
        let map = omp::demos::demos().into_iter().find(|d| d.id == format!("wbm_{id}")).unwrap();
        let a = run(&(map.build)(), 0);
        let b = run(&omp::demos::wbm::wbm_demo(id), 0);
        let spl = |r: &CaseResult| {
            r.spectra
                .iter()
                .filter(|s| s.name.starts_with("SPL"))
                .map(|s| (s.name.clone(), s.data.clone()))
                .collect::<Vec<_>>()
        };
        let (sa, sb) = (spl(&a), spl(&b));
        assert_eq!(sa.len(), sb.len(), "{id}: microphones");
        let tol = if exact.contains(id) { 1e-3 } else { 0.05 };
        for (x, y) in sa.iter().zip(&sb) {
            assert_eq!(x.0, y.0, "{id}");
            for (u, v) in x.1.iter().zip(&y.1) {
                assert!((u - v).abs() <= tol, "{id} {}: {u} vs {v}", x.0);
            }
        }
    }
}
