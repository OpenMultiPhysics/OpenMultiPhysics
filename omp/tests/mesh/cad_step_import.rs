//! Mesher check: OpenCASCADE STEP import of Chrono's `cascade/assembly.stp` (in metres; `STEPControl_Reader::OneShape`
//! transfers the file's three top-level `SHAPE_DEFINITION_REPRESENTATION` roots — `Assem1`, `body1`, and `body2` —
//! yielding bounding box [-0.090, -0.028, -0.132] .. [0.096, 0.078, 0.155] m, diagonal 0.358 m).
//! Skipped when built without OpenCASCADE unless `OMP_REQUIRE_OCCT=1` is set (which fails fast).

use crate::common::assert_abs_below;

#[test]
fn cad_step_import() {
    if !crate::common::require_or_skip("OMP_REQUIRE_OCCT", omp::chrono::cad_available(), "OpenCASCADE") {
        return;
    }
    let path = format!("{}/cascade/assembly.stp", omp::chrono::data_dir().trim_end_matches('/'));
    let (v, t) = omp::fe::io::read_surface(&path).expect("STEP import");
    assert!(t.len() > 100, "{} triangles", t.len());
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in &v {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let diag = ((hi[0] - lo[0]).powi(2) + (hi[1] - lo[1]).powi(2) + (hi[2] - lo[2]).powi(2)).sqrt();
    println!("{} vertices, {} triangles, bounding box {lo:?} .. {hi:?} (diag {diag:.3} m)", v.len(), t.len());
    // Known bounding box of cascade/assembly.stp in metres from STEPControl_Reader::TransferRoots().
    let exp_lo = [-0.0900, -0.0280, -0.1322];
    let exp_hi = [0.0960, 0.0780, 0.1550];
    let exp_diag = 0.3582;
    for k in 0..3 {
        assert_abs_below(lo[k], exp_lo[k], 5e-3, &format!("bbox lo[{k}]"));
        assert_abs_below(hi[k], exp_hi[k], 5e-3, &format!("bbox hi[{k}]"));
    }
    assert_abs_below(diag, exp_diag, 5e-3, "bbox diagonal");
    // a body built from the STEP file
    let obj = omp::fe::io::surface_as_obj(&path).unwrap();
    assert!(std::path::Path::new(&obj).exists());
}
