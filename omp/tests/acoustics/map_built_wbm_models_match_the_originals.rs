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
        let mut p_map = (map.build)();
        let mut p_orig = omp::demos::wbm::wbm_demo(id);
        // Align both runs on the same frequency grid (preserve the map-built example's frequency range
        // and use the original 6-point sweep count so both evaluate the exact same frequencies).
        p_orig.study.f_min = p_map.study.f_min;
        p_orig.study.f_max = p_map.study.f_max;
        p_map.study.n_freq = p_orig.study.n_freq;
        let a = run(&p_map, 0);
        let b = run(&p_orig, 0);
        let spl = |r: &CaseResult| {
            r.spectra
                .iter()
                .filter(|s| s.name.starts_with("SPL"))
                .map(|s| (s.name.clone(), s.freq.clone(), s.data.clone()))
                .collect::<Vec<_>>()
        };
        let (sa, sb) = (spl(&a), spl(&b));
        assert_eq!(sa.len(), sb.len(), "{id}: microphones");
        let tol = if exact.contains(id) { 1e-3 } else { 0.05 };
        for (x, y) in sa.iter().zip(&sb) {
            assert_eq!(x.0, y.0, "{id}");
            assert_eq!(x.1, y.1, "{id} {}: frequency grid mismatch", x.0);
            assert_eq!(x.2.len(), y.2.len(), "{id} {}: sample count mismatch", x.0);
            for (u, v) in x.2.iter().zip(&y.2) {
                assert!((u - v).abs() <= tol, "{id} {}: {u} vs {v}", x.0);
            }
        }
    }
}
