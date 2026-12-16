//! A saved result file gives back exactly the result that was saved.
//!
//! An `.ompr` file is the record of a study: engineers archive it, diff it and re-open it months
//! later. The reference is the in-memory `CaseResult` that was written. Time and channel data are
//! stored natively as f64 and everything else as JSON with round-trip float formatting, so the
//! expected difference is exactly zero (no tolerance): the serialized form of the loaded result
//! must equal the serialized form of the saved result, key by key. A missing or reordered field,
//! a mode shape, spectrum, curve or PDE field lost by the writer, or a float written with fewer
//! digits shows up as a differing key.
//!
//! One example per result family is used, each chosen because its result carries that family:
//!   * Modal: `cantilever_modal` (natural frequencies and mode shapes),
//!   * Frequency: `el_rlc_ac` (spectra),
//!   * curve-producing: `el_cmos_inverter` (DC sweep curves),
//!   * PDE: `pde_room_modes_2d` (fields and modal metrics) and `pde_heat_slab_cooling` (fields
//!     with time samples).
//! Optimization and Monte Carlo archives are stored next to the results and are compared with
//! `PartialEq`. NaN values serialize to `null` and read back as NaN, which compares equal in the
//! serialized form (the same convention the file format uses for failed evaluations).

use crate::common::*;
use omp::opt::schema::{Candidate, KpiStats, MonteCarloResult, OptimizationResult};
use serde_json::Value as Json;
use std::path::PathBuf;

struct Temp(PathBuf);

impl Temp {
    fn new(tag: &str) -> Self {
        Temp(std::env::temp_dir().join(format!("omp_reload_{}_{}.ompr", tag, std::process::id())))
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Keys at which two serialized results differ, with a short description of the difference.
fn differing_keys(a: &Json, b: &Json) -> Vec<String> {
    let (Some(x), Some(y)) = (a.as_object(), b.as_object()) else { return vec!["<not objects>".into()] };
    let mut keys: Vec<&String> = x.keys().chain(y.keys()).collect();
    keys.sort();
    keys.dedup();
    let mut out = Vec::new();
    for k in keys {
        match (x.get(k), y.get(k)) {
            (Some(p), Some(q)) if p == q => {}
            (Some(p), Some(q)) => {
                let (sp, sq) = (p.to_string(), q.to_string());
                let cut = |s: &str| s.chars().take(120).collect::<String>();
                out.push(format!("{k}: saved {} ... reloaded {}", cut(&sp), cut(&sq)));
            }
            (Some(_), None) => out.push(format!("{k}: missing after reload")),
            (None, Some(_)) => out.push(format!("{k}: appeared after reload")),
            (None, None) => {}
        }
    }
    out
}

/// Runs the example, saves model and result, loads them again and returns both results.
fn round_trip(id: &str) -> (CaseResult, CaseResult) {
    let p = demo_id(id);
    let r = run(&p, 0);
    let tmp = Temp::new(id);
    omp::run::save_file(&tmp.0, &p, Some(std::slice::from_ref(&r))).unwrap_or_else(|e| panic!("{id}: save: {e}"));
    let (q, rs) = omp::run::load_file(&tmp.0).unwrap_or_else(|e| panic!("{id}: load: {e}"));
    assert_eq!(p, q, "{id}: the model changed in the file");
    assert_eq!(rs.len(), 1, "{id}: results stored: 1, loaded: {}", rs.len());
    let back = rs.into_iter().next().unwrap();
    let (a, b) = (serde_json::to_value(&r).unwrap(), serde_json::to_value(&back).unwrap());
    let diff = differing_keys(&a, &b);
    assert!(
        diff.is_empty(),
        "{id}: the reloaded result differs from the saved one in {} key(s):\n  {}",
        diff.len(),
        diff.join("\n  ")
    );
    // the native f64 columns are the part of the file that is not JSON: compare the bits
    assert_eq!(r.time.len(), back.time.len(), "{id}: time samples");
    for (i, (x, y)) in r.time.iter().zip(&back.time).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "{id}: time[{i}] saved {x:e} reloaded {y:e}");
    }
    assert_eq!(r.data.len(), back.data.len(), "{id}: data columns");
    for (k, (col, col2)) in r.data.iter().zip(&back.data).enumerate() {
        assert_eq!(col.len(), col2.len(), "{id}: channel {} length", r.channels[k].name);
        for (i, (x, y)) in col.iter().zip(col2).enumerate() {
            assert!(
                x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()),
                "{id}: {}:{}[{i}] saved {x:e} reloaded {y:e}",
                r.channels[k].comp,
                r.channels[k].name
            );
        }
    }
    (r, back)
}

#[test]
fn modal_result_with_mode_shapes_reloads_identically() {
    let (r, _) = round_trip("cantilever_modal");
    assert!(r.modes.len() >= 5, "the modal result has only {} modes; the comparison would prove little", r.modes.len());
}

#[test]
fn frequency_result_with_spectra_reloads_identically() {
    let (r, _) = round_trip("el_rlc_ac");
    assert!(!r.spectra.is_empty(), "the frequency study stored no spectra");
    assert!(r.spectra.iter().all(|s| s.freq.len() > 10), "spectra are too short to be a sweep");
}

#[test]
fn curve_result_reloads_identically() {
    let (r, _) = round_trip("el_cmos_inverter");
    assert!(!r.curves.is_empty(), "the DC sweep stored no curves");
    assert!(r.curves.iter().all(|c| c.x.len() >= 10), "curves hold fewer than 10 points");
}

#[test]
fn pde_field_results_reload_identically() {
    let (r, _) = round_trip("pde_room_modes_2d");
    assert!(!r.pde_fields.is_empty(), "no PDE field stored");
    assert!(!r.metrics.is_empty(), "no modal metrics stored");
    let (r2, _) = round_trip("pde_heat_slab_cooling");
    assert!(!r2.pde_fields.is_empty(), "no PDE field stored");
    assert!(r2.time.len() > 5, "the slab-cooling history has {} samples", r2.time.len());
}

#[test]
fn optimization_and_monte_carlo_archives_reload_identically() {
    let p = demo_id("el_rc_step");
    let r = run(&p, 0);
    let opt = OptimizationResult {
        var_names: vec!["R".into(), "C".into()],
        var_units: vec!["Ω".into(), "F".into()],
        obj_names: vec!["settle".into()],
        obj_units: vec!["s".into()],
        con_names: vec!["vmax".into()],
        method_used: "BayesianOpt".into(),
        candidates: vec![
            Candidate {
                id: 0,
                params: vec![1000.0, 1e-6],
                objectives: vec![5.0e-3],
                constraints: vec![-0.25],
                feasible: true,
                max_violation: 0.0,
                wall_time: 0.125,
                ..Default::default()
            },
            Candidate {
                id: 1,
                params: vec![2200.0, 4.7e-7],
                objectives: vec![1.0 / 3.0],
                constraints: vec![0.1],
                feasible: false,
                max_violation: 0.1,
                wall_time: 0.5,
                ..Default::default()
            },
        ],
        pareto_indices: vec![0],
        best_index: Some(0),
        convergence: vec![(0, 5.0e-3), (1, 4.0e-3)],
        wall_time: 0.625,
        ..Default::default()
    };
    let mc = MonteCarloResult {
        var_names: vec!["R".into()],
        samples_x: vec![vec![990.0], vec![1010.5], vec![1.0 / 7.0]],
        output_names: vec!["tau".into()],
        samples_y: vec![vec![9.9e-4], vec![1.0105e-3], vec![f64::NAN]],
        n_feasible: 2,
        n_failed: 1,
        pf: 1.0 / 3.0,
        stats: vec![KpiStats::default()],
        wall_time: 1.5,
        ..Default::default()
    };
    let tmp = Temp::new("opt_mc");
    omp::run::save_file_full(&tmp.0, &p, Some(std::slice::from_ref(&r)), Some(&opt), Some(&mc)).unwrap();
    let (q, rs, o2, m2) = omp::run::load_file_full(&tmp.0).unwrap();
    assert_eq!(p, q, "model changed in the file");
    assert_eq!(rs.len(), 1);
    let o2 = o2.expect("optimization archive missing after reload");
    let m2 = m2.expect("Monte Carlo archive missing after reload");
    assert_eq!(opt, o2, "optimization archive differs after reload");
    // NaN is not equal to itself: compare the serialized forms (null for NaN) for the Monte Carlo archive
    let (a, b) = (serde_json::to_value(&mc).unwrap(), serde_json::to_value(&m2).unwrap());
    let diff = differing_keys(&a, &b);
    assert!(diff.is_empty(), "Monte Carlo archive differs after reload in:\n  {}", diff.join("\n  "));
    assert!(m2.samples_y[2][0].is_nan(), "the NaN of a failed sample was not kept: {}", m2.samples_y[2][0]);
}
