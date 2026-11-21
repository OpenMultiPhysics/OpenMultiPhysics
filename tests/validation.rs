//! End-to-end validation of the wave based solver against exact solutions.

use std::sync::Arc;
use wbm::geom::V3;
use wbm::solver::{self, Settings};
use wbm::{analytic, examples};

fn rel_error(id: &str, freq: f64, n: f64) -> f64 {
    let m = examples::by_id(id).unwrap();
    let prep = Arc::new(m.prepare().unwrap());
    let sol = solver::solve(prep.clone(), &Settings::new(freq, n)).unwrap();
    let an = m.analytic.as_ref().unwrap();
    let (mut num, mut den) = (0.0, 0.0);
    for i in 0..15 {
        for j in 0..15 {
            let (x, y) = (-2.0 + 4.0 * i as f64 / 14.0, -2.0 + 4.0 * j as f64 / 14.0);
            let p = if m.is_3d() { V3::new(x, y, 0.3) } else { V3::xy(x, y) };
            let (Some(v), Some(ex)) = (sol.eval(p), analytic::pressure(an, p, sol.k.re, sol.rho, sol.c.re, m.incident.as_ref())) else {
                continue;
            };
            num += (v.p - ex).norm_sqr();
            den += ex.norm_sqr();
        }
    }
    (num / den).sqrt()
}

#[test]
fn rigid_cylinder_converges() {
    let e1 = rel_error("cyl_rigid", 500.0, 1.0);
    let e3 = rel_error("cyl_rigid", 500.0, 3.0);
    assert!(e3 < 1e-6 && e3 < e1, "e1={e1} e3={e3}");
}

#[test]
fn soft_cylinder() {
    assert!(rel_error("cyl_soft", 500.0, 2.0) < 1e-4);
}

#[test]
fn rigid_and_soft_sphere() {
    assert!(rel_error("sphere_rigid", 400.0, 2.0) < 1e-4);
    assert!(rel_error("sphere_soft", 400.0, 2.0) < 1e-4);
}

#[test]
fn radiators_and_multidomain_duct_are_exact() {
    assert!(rel_error("pulsating_cyl", 300.0, 1.0) < 1e-10);
    assert!(rel_error("pulsating_sphere", 500.0, 1.0) < 1e-10);
    assert!(rel_error("duct2d", 400.0, 2.0) < 1e-10);
}

#[test]
fn far_field_matches_exact() {
    let m = examples::by_id("cyl_rigid").unwrap();
    let prep = Arc::new(m.prepare().unwrap());
    let sol = solver::solve(prep, &Settings::new(500.0, 2.5)).unwrap();
    for t in [0.0f64, 1.0, 2.0, 3.0] {
        let d = V3::xy(t.cos(), t.sin());
        let a = sol.far_field(d).unwrap();
        let b = analytic::far_field(m.analytic.as_ref().unwrap(), d, sol.k.re, sol.rho, sol.c.re, m.incident.as_ref()).unwrap();
        assert!((a - b).norm() < 1e-4 * b.norm().max(1e-3), "θ={t}: {a} vs {b}");
    }
}

#[test]
fn every_example_solves() {
    for e in examples::all() {
        let m = (e.build)();
        let prep = Arc::new(m.prepare().unwrap_or_else(|err| panic!("{}: {err}", e.id)));
        let sol = solver::solve(prep, &Settings::new(m.defaults.freq, m.defaults.n_trunc)).unwrap();
        assert!(sol.stats.residual < 1e-6, "{}: residual {}", e.id, sol.stats.residual);
    }
}

// ---- Bergen (2010) extensions

#[test]
fn impedance_sphere_matches_exact() {
    let e = rel_error("impedance_sphere", 400.0, 1.5);
    assert!(e < 1e-4, "{e}");
}

#[test]
fn multi_level_transparent_level_is_exact() {
    let e = rel_error("ml_transparent", 400.0, 2.0);
    assert!(e < 1e-3, "{e}");
}

#[test]
fn semi_unbounded_hemisphere_and_piston() {
    let e = rel_error("hemisphere_baffle", 400.0, 1.5);
    assert!(e < 1e-4, "{e}");
    let e = rel_error("piston_baffle", 500.0, 2.0);
    assert!(e < 1e-2, "{e}");
}

#[test]
fn hybrid_fe_wb_matches_exact() {
    let e = rel_error("fe_monopole", 250.0, 1.5);
    assert!(e < 1e-2, "monopole {e}");
    let e = rel_error("fe_sphere", 300.0, 1.5);
    assert!(e < 1e-2, "sphere {e}");
}

#[test]
fn imported_mesh_builds_a_hybrid_model() {
    let m = examples::model_from_mesh("models/gearbox.obj").unwrap();
    let prep = Arc::new(m.prepare().unwrap());
    let mesh = prep.fe.as_ref().unwrap();
    assert_eq!(mesh.patch_names.len(), 5);
    let sol = solver::solve(prep, &Settings::new(300.0, 1.5)).unwrap();
    assert!(sol.eval(V3::new(1.0, 0.0, 0.0)).unwrap().p.norm() > 0.0);
}
