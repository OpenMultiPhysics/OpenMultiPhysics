//! save and open with results.

mod common;
use common::*;

#[test]
fn save_and_open_with_results() {
    let p = demo("Slider-crank");
    let r = run(&p, 0);
    let path = std::env::temp_dir().join(format!("omp_test_{}.ompr", std::process::id()));
    omp::run::save_file(&path, &p, Some(std::slice::from_ref(&r))).unwrap();
    let (q, rs) = omp::run::load_file(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    assert_eq!(p, q);
    assert_eq!(rs.len(), 1);
    assert_eq!(rs[0].channels.len(), r.channels.len());
    assert_eq!(rs[0].frames.len(), r.frames.len());
    assert_eq!(rs[0].data[0].len(), r.data[0].len());
    // plain models still open (no results)
    let plain = std::env::temp_dir().join(format!("omp_test_{}.omp.json", std::process::id()));
    omp::run::save_file(&plain, &p, None).unwrap();
    let (q2, rs2) = omp::run::load_file(&plain).unwrap();
    let _ = std::fs::remove_file(&plain);
    assert_eq!(p, q2);
    assert!(rs2.is_empty());
}
