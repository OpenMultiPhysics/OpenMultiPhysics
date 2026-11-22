//! WBM validation: imported mesh builds a hybrid model.

mod common;
use common::*;

#[test]
fn imported_mesh_builds_a_hybrid_model() {
    let m = examples::model_from_mesh("models/gearbox.obj").unwrap();
    let prep = Arc::new(m.prepare().unwrap());
    let mesh = prep.fe.as_ref().unwrap();
    assert_eq!(mesh.patch_names.len(), 5);
    let sol = solver::solve(prep, &Settings::new(300.0, 1.5)).unwrap();
    assert!(sol.eval(V3::new(1.0, 0.0, 0.0)).unwrap().p.norm() > 0.0);
}
