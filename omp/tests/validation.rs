//! End-to-end checks: model map → Chrono → results, compared with closed-form solutions.

use omp::demos::demos;
use omp::model::{Project, StudyKind};
use omp::run::{CaseResult, run_case};
use std::sync::atomic::AtomicBool;

fn demo(name: &str) -> Project {
    let d = demos().into_iter().find(|d| d.name.starts_with(name)).unwrap_or_else(|| panic!("demo {name}"));
    (d.build)()
}

fn run(p: &Project, case: usize) -> CaseResult {
    let r = run_case(p, case, &AtomicBool::new(false), &mut |_| {});
    assert!(r.error.is_none(), "{}: {:?}", p.name, r.error);
    r
}

fn channel(r: &CaseResult, comp: &str, name: &str) -> Vec<f64> {
    let k = r.channels.iter().position(|c| c.comp == comp && c.name == name).unwrap_or_else(|| panic!("channel {comp}:{name}"));
    r.data[k].clone()
}

#[test]
fn torsional_modes_match_eigenvalues() {
    let r = run(&demo("Torsional vibration"), 0);
    // det(K − ω²J) = 0 for J = diag(1.2, 0.4, 0.8), k = 5e4, 2e4, 1e4 (computed independently)
    let exact = [12.86481405, 31.9231094, 50.09404289];
    assert_eq!(r.modes.len(), 3);
    for (m, e) in r.modes.iter().zip(exact) {
        assert!((m.freq - e).abs() / e < 1e-6, "{} vs {e}", m.freq);
    }
}

#[test]
fn cantilever_beam_first_modes() {
    let r = run(&demo("Cantilever beam"), 0);
    let (e, rho, l): (f64, f64, f64) = (100e6, 1000.0, 6.0);
    let f = |b: f64, h: f64| 1.875104f64.powi(2) / (2.0 * std::f64::consts::PI * l * l) * (e * b * h.powi(3) / 12.0 / (rho * b * h)).sqrt();
    let weak = f(0.3, 0.05);
    let strong = f(0.05, 0.3);
    assert!((r.modes[0].freq - weak).abs() / weak < 0.01, "{} vs {weak}", r.modes[0].freq);
    assert!((r.modes[1].freq - strong).abs() / strong < 0.01, "{} vs {strong}", r.modes[1].freq);
}

#[test]
fn elastic_block_keeps_degenerate_bending_pairs() {
    let r = run(&demo("Elastic block"), 0);
    assert!(r.modes.len() >= 4);
    assert!((r.modes[0].freq - r.modes[1].freq).abs() / r.modes[0].freq < 1e-6);
    // coarse hexahedra are stiffer than Euler-Bernoulli (22.8 Hz)
    assert!(r.modes[0].freq > 22.0 && r.modes[0].freq < 27.0, "{}", r.modes[0].freq);
}

#[test]
fn clamped_plate_first_mode() {
    let r = run(&demo("Clamped plate"), 0);
    // Kirchhoff cantilever plate (a/b = 1.5): f1 ≈ 3.516/(2π a²)·√(D/ρh) ≈ 9.2 Hz
    let (e, nu, rho, h, a): (f64, f64, f64, f64, f64) = (7e10, 0.33, 2700.0, 0.004, 0.6);
    let d = e * h.powi(3) / (12.0 * (1.0 - nu * nu));
    let f1 = 3.516 / (2.0 * std::f64::consts::PI * a * a) * (d / (rho * h)).sqrt();
    assert!((r.modes[0].freq - f1).abs() / f1 < 0.06, "{} vs {f1}", r.modes[0].freq);
}

#[test]
fn planetary_reduction() {
    let r = run(&demo("Planetary gear"), 0);
    let carrier = channel(&r, "Carrier", "speed");
    let sun = channel(&r, "Sun", "speed");
    // ring held by the brake: ω_carrier = ω_sun / (1 − t0), t0 = −2.5
    let (wc, ws) = (*carrier.last().unwrap(), *sun.last().unwrap());
    assert!((wc - ws / 3.5).abs() < 1e-3 * ws, "{wc} vs {}", ws / 3.5);
}

#[test]
fn slider_crank_kinematics() {
    let r = run(&demo("Slider-crank"), 0);
    let w = channel(&r, "Crank", "angular velocity z");
    assert!((w.last().unwrap() - 2.0 * std::f64::consts::PI).abs() < 1e-6);
    // piston stroke = 2 × crank radius (0.2 m)
    let x = channel(&r, "Piston", "position x");
    let stroke = x.iter().cloned().fold(f64::NEG_INFINITY, f64::max) - x.iter().cloned().fold(f64::INFINITY, f64::min);
    assert!((stroke - 0.4).abs() < 5e-3, "stroke {stroke}");
}

#[test]
fn spring_mass_cases_have_expected_periods() {
    let p = demo("Spring-mass");
    for (case, k) in [(0usize, 2000.0), (2, 15000.0)] {
        let r = run(&p, case);
        // free vibration after the bump (t > 0.6 s): count zero crossings of z − mean
        let z = channel(&r, "Mass", "position z");
        let pts: Vec<(f64, f64)> = r.time.iter().cloned().zip(z).filter(|(t, _)| *t > 0.6).collect();
        let mean = pts.iter().map(|p| p.1).sum::<f64>() / pts.len() as f64;
        let cross: Vec<f64> = pts.windows(2).filter(|w| (w[0].1 - mean) * (w[1].1 - mean) < 0.0).map(|w| w[0].0).collect();
        let period = 2.0 * (cross[cross.len() - 1] - cross[0]) / (cross.len() - 1) as f64;
        let exact = 2.0 * std::f64::consts::PI * (10.0 / k as f64).sqrt();
        assert!((period - exact).abs() / exact < 0.05, "case {case}: {period} vs {exact}");
    }
}

#[test]
fn thermal_expansion_magnitude() {
    let r = run(&demo("Thermo-elastic bar"), 0);
    let tmean = *channel(&r, "Bar", "part temperature mean").last().unwrap();
    let ux = *channel(&r, "Bar", "face x1 mean displacement x").last().unwrap();
    let est = 1.2e-5 * (tmean - 293.0) * 0.2;
    assert!(ux > 0.0 && (ux - est).abs() / est < 0.25, "{ux} vs {est}");
}

#[test]
fn all_demos_are_valid() {
    for d in demos() {
        let p = (d.build)();
        let errs: Vec<String> = omp::validate::validate(&p).into_iter().filter(|i| i.error).map(|i| i.text(&p)).collect();
        assert!(errs.is_empty(), "{}: {:?}", d.name, errs);
    }
}

#[test]
fn validation_refuses_bad_connections() {
    use omp::model::PortRef;
    let mut p = Project::default();
    let body = p.add("body", [0.0, 0.0]);
    let t = p.add("temperature_bc", [100.0, 0.0]);
    let pr = p.add("pressure", [200.0, 0.0]);
    let sh = p.add("shaft", [300.0, 0.0]);
    let r = |c: u32, port: &str| PortRef { comp: c, port: port.into() };
    // thermal BC on a rigid body, pressure on a rigid body, shaft to frame
    assert!(omp::validate::check_connection(&p, &r(t, "surface"), &r(body, "frame")).is_err());
    assert!(omp::validate::check_connection(&p, &r(pr, "surface"), &r(body, "frame")).is_err());
    assert!(omp::validate::check_connection(&p, &r(sh, "shaft"), &r(body, "frame")).is_err());
    let f = p.add("fixed_support", [400.0, 0.0]);
    assert!(omp::validate::check_connection(&p, &r(f, "to"), &r(body, "frame")).is_ok());
    // unconnected boundary condition is an error before running
    assert!(omp::validate::validate(&p).iter().any(|i| i.error && i.comp == Some(t)));
}

#[test]
fn joint_auto_location() {
    // the crank pin of the slider-crank demo is placed automatically at the crank/rod overlap
    let p = demo("Slider-crank");
    let b = omp::assemble::assemble(&p, 0).unwrap();
    let pin = p.components.iter().find(|c| c.name == "CrankPin").unwrap().id;
    let (_, _, pos) = b.resolved.iter().find(|r| r.0 == pin).unwrap();
    assert!((pos[0] - 0.2).abs() < 1e-9 && pos[1].abs() < 1e-9 && pos[2].abs() < 1e-9, "{pos:?}");
}

#[test]
fn static_tet_beam_deflection() {
    // demo_FEA_basic: tetrahedral cantilever, δ = FL³/(3EI) (linear tets are stiffer)
    let r = run(&demo("Tetrahedral beam"), 0);
    let d = channel(&r, "Bar", "tip mean displacement z");
    let ei = 2.1e11 * 0.1f64.powi(4) / 12.0;
    let exact = -1e4 / (3.0 * ei);
    let got = *d.last().unwrap();
    assert!(got < 0.0 && got / exact > 0.5 && got / exact < 1.05, "{got} vs {exact}");
}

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
    assert_eq!(p.components.iter().filter(|c| c.kind == "fixed_support").count(), 2);
    let ball = p.components.iter().find(|c| c.name == "Ball").unwrap();
    assert_eq!(ball.params.get("radius"), Some(&omp::model::Value::Num(0.3)));
    let r = run(&p, 0);
    assert!(!r.modes.is_empty());
}

#[test]
fn all_demos_run() {
    for d in demos() {
        let p = (d.build)();
        if std::env::var("OMP_SKIP_SLOW").is_ok() && (d.topic == "Vehicle" || d.topic.starts_with("Acoustics")) {
            continue;
        }
        for (i, c) in p.cases.cases.iter().enumerate() {
            if !c.active {
                continue;
            }
            let r = run(&p, i);
            match p.study.kind {
                StudyKind::Modal => assert!(!r.modes.is_empty(), "{}", d.name),
                _ => assert!(r.time.len() >= 2, "{}", d.name),
            }
            for (k, ch) in r.channels.iter().enumerate() {
                assert!(r.data[k].iter().all(|v| v.is_finite()), "{}: {}:{} not finite", d.name, ch.comp, ch.name);
            }
        }
    }
}

#[test]
fn json_roundtrip() {
    for d in demos() {
        let p = (d.build)();
        let s = serde_json::to_string(&p).unwrap();
        let mut q: Project = serde_json::from_str(&s).unwrap();
        assert_eq!(p, q);
        // current models need no migration
        omp::migrate::migrate(&mut q);
        assert_eq!(p, q, "{}", d.name);
    }
}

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

#[test]
fn base64_roundtrip() {
    for n in 0..40usize {
        let data: Vec<u8> = (0..n).map(|i| (i * 37 + 11) as u8).collect();
        let e = omp::model::base64_encode(&data);
        assert_eq!(e.len() % 4, 0);
        assert_eq!(omp::model::base64_decode(&e).unwrap(), data, "n = {n}");
    }
    assert_eq!(omp::model::base64_encode(b"Man"), "TWFu");
    assert_eq!(omp::model::base64_encode(b"Ma"), "TWE=");
}

#[test]
fn map_built_wbm_models_match_the_originals() {
    // WBM examples rebuilt on the map from acoustic components give the same spectra as the
    // hardcoded WBM application models (identical geometry: exact; re-partitioned: close)
    let exact = ["cyl_rigid", "cyl_soft", "pulsating_cyl", "duct2d", "sphere_rigid", "sphere_soft", "cube_rigid", "cube_source", "pulsating_sphere", "impedance_sphere", "room", "ml_spheres"];
    let close = ["square_rigid", "two_cylinders", "sonic_crystal"];
    for id in exact.iter().chain(close.iter()) {
        let map = omp::demos::demos().into_iter().find(|d| d.id == format!("wbm_{id}")).unwrap();
        let a = run(&(map.build)(), 0);
        let b = run(&omp::demos::wbm_demo(id), 0);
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
