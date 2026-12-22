//! legacy models migrate.

use crate::common::*;

#[test]
fn legacy_models_migrate() {
    // a model saved by the previous version: body 'size' for a sphere, a 'fixed' body,
    // plate edges clamped through attributes
    let json = r#"{"name":"old","components":[
        {"id":1,"kind":"body","name":"Ball","pos":[0,0],"params":{"shape":{"Choice":"Sphere"},"size":{"Vec3":[0.3,0,0]},"fixed":{"Bool":true}}},
        {"id":2,"kind":"plate","name":"Plate","pos":[100,0],"params":{"bc_x0":{"Choice":"Fixed"}}}],
        "connections":[],"study":{"kind":"Modal","t_end":1,"dt":0.001,"out_dt":0.01,"integrator":"Hht","max_iters":10,"tol":0,"gravity":[0,0,0],"n_modes":4,"damped_modal":false,"modal_preload":false,"static_nonlinear":true},"next_id":3}"#;
    let mut p: Project = serde_json::from_str(json).unwrap();
    let log = omp::migrate::migrate(&mut p);
    assert!(!log.is_empty());
    // the clamped plate edge becomes a Fixed Support; 'fixed' is a body attribute (immovable body) again
    assert_eq!(p.components.iter().filter(|c| c.kind == "fixed_support").count(), 1);
    let ball = p.components.iter().find(|c| c.name == "Ball").unwrap();
    let ball_asset = p.geometry(ball.geom.as_ref().expect("Ball geom").asset_id).expect("Ball asset");
    assert!(matches!(
        ball_asset.features.first().map(|f| &f.shape),
        Some(omp::geom::GeomOp::Sphere { radius: omp::geom::ParamNum::Num(r), .. }) if (*r - 0.3).abs() < 1e-12
    ));
    assert_eq!(ball.params.get("fixed"), Some(&omp::model::Value::Bool(true)));
    let r = run(&p, 0);
    assert!(!r.modes.is_empty());
    // the migrated plate is clamped on one edge and the sphere is immovable: no rigid-body mode, so every natural
    // frequency is finite and positive, and the modes come out in ascending order
    let f: Vec<f64> = r.modes.iter().map(|m| m.freq).collect();
    assert!(f.iter().all(|x| x.is_finite() && *x > 0.0), "natural frequencies {f:?}");
    assert!(f.windows(2).all(|w| w[0] <= w[1]), "natural frequencies not ascending: {f:?}");
}
