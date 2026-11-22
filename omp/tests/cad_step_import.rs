//! Mesher check: cad step import.

mod common;

#[test]
fn cad_step_import() {
    if !omp::chrono::cad_available() {
        eprintln!("skipped: built without OpenCASCADE");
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
    // metres (STEP files are converted from their own units)
    assert!(diag > 0.01 && diag < 100.0);
    // a body built from the STEP file
    let obj = omp::fe::io::surface_as_obj(&path).unwrap();
    assert!(std::path::Path::new(&obj).exists());
}
