//! `Component::material` / `Component::table_links` and their resolution by `Project::resolve_choice_params`.
//!
//! Serialization: both fields are `#[serde(default)]` and are skipped while empty, so a model written before they existed
//! loads unchanged and a model that does not use them is written byte-for-byte as before (JSON roundtrip of old models is
//! the identity). With values set they survive the roundtrip.
//!
//! Table links (checked against the table's own data, an independent reference for each case):
//! * a curve attribute linked to a 1D `Linear` table becomes `FnSpec::Table` with exactly the table's points;
//! * a 1D Akima / PCHIP table is resampled to a piecewise linear curve of at most 513 points (n = 8 per knot clamped to
//!   64..512 intervals). At the knots the curve equals the table; between samples a linear interpolant of a cubic spline
//!   with sample spacing h differs from it by at most h² max|s''| / 8 (Cauchy interpolation error); for `sin` knots at unit
//!   spacing, max|s''| ≲ 1.5 and h = 8/72, so the bound is about 2.3e-3 and 5e-3 is used. PCHIP keeps its shape: data
//!   that step from 0 to 1 never leave [0, 1] after resampling (Fritsch & Carlson, 1980);
//! * a 2D table named in `psi_lut` / `force_lut` of an `el_solenoid` becomes the LUT JSON
//!   `{"i_grid": axis 0, "x_grid": axis 1, "vals": row-major values}`.

use crate::common::*;
use omp::materials::{TableAsset, TableAxis, TableExtrap, TableInterp};
use serde_json::Value as Json;
use std::borrow::Cow;

fn th_temperature(p: &mut Project) -> u32 {
    let id = p.add("th_temperature", [0.0, 0.0]);
    p.set(id, "T", Value::Func(FnSpec::Const { v: 300.0 }));
    id
}

fn pts_of(v: &Value) -> Vec<[f64; 2]> {
    match v {
        Value::Func(FnSpec::Table { pts }) => pts.clone(),
        other => panic!("expected a table function, got {other:?}"),
    }
}

/// Piecewise linear interpolation of ascending points (flat outside).
fn pl(pts: &[[f64; 2]], x: f64) -> f64 {
    if x <= pts[0][0] {
        return pts[0][1];
    }
    for w in pts.windows(2) {
        if x <= w[1][0] {
            return w[0][1] + (w[1][1] - w[0][1]) * (x - w[0][0]) / (w[1][0] - w[0][0]);
        }
    }
    pts[pts.len() - 1][1]
}

#[test]
fn old_component_json_without_new_fields_loads_and_roundtrips_unchanged() {
    let mut p = Project::default();
    let id = th_temperature(&mut p);
    let c = p.comp(id).unwrap().clone();
    assert!(c.material.is_none() && c.table_links.is_empty());

    // fields at their defaults are not written
    let mut j = serde_json::to_value(&c).unwrap();
    let o = j.as_object().unwrap();
    assert!(!o.contains_key("material"), "empty material must be skipped: {j}");
    assert!(!o.contains_key("table_links"), "empty table_links must be skipped: {j}");

    // an old file (without the keys) loads with the defaults and writes back the same JSON
    let old = j.clone();
    let back: omp::model::Component = serde_json::from_value(old.clone()).expect("old component loads");
    assert_eq!(back, c);
    assert_eq!(serde_json::to_value(&back).unwrap(), old, "old JSON must roundtrip unchanged");

    // explicit `null` / empty map (written by hand or other tools) also load
    j["material"] = Json::Null;
    j["table_links"] = serde_json::json!({});
    let back: omp::model::Component = serde_json::from_value(j).expect("null / empty values load");
    assert_eq!(back, c);
}

#[test]
fn material_and_table_links_roundtrip_when_set() {
    let mut p = Project::default();
    let id = th_temperature(&mut p);
    {
        let c = p.comp_mut(id).unwrap();
        c.material = Some("steel_s355".into());
        c.table_links.insert("T".into(), "T_of_t".into());
    }
    let s = serde_json::to_string(&p).unwrap();
    let j: Json = serde_json::from_str(&s).unwrap();
    let cj = &j["components"][0];
    assert_eq!(cj["material"], "steel_s355");
    assert_eq!(cj["table_links"]["T"], "T_of_t");
    let q: Project = serde_json::from_str(&s).unwrap();
    assert_eq!(q, p);
    let c = q.comp(id).unwrap();
    assert_eq!(c.material.as_deref(), Some("steel_s355"));
    assert_eq!(c.table_links.get("T").map(String::as_str), Some("T_of_t"));
}

#[test]
fn linear_1d_table_link_gives_the_table_points() {
    let xs = vec![0.0, 1.0, 2.0, 4.0];
    let ys = vec![3.0, 5.0, 4.0, 10.0];
    let mut p = Project::default();
    p.tables.push(
        TableAsset::new_1d("t_lin", "t", "s", xs.clone(), ys.clone(), "K", TableInterp::Linear, TableExtrap::Clamp)
            .unwrap(),
    );
    let id = th_temperature(&mut p);
    p.comp_mut(id).unwrap().table_links.insert("T".into(), "t_lin".into());

    let r = p.resolve_choice_params(0);
    assert!(matches!(r, Cow::Owned(_)), "a table link makes the resolved project an owned copy");
    let pts = pts_of(r.comp(id).unwrap().params.get("T").unwrap());
    let expect: Vec<[f64; 2]> = xs.iter().zip(&ys).map(|(&x, &y)| [x, y]).collect();
    assert_eq!(pts, expect, "linear table: curve points equal the table data");

    // the stored model is untouched (the stored function is the copy shown in the editor)
    assert!(!matches!(p.comp(id).unwrap().params.get("T"), Some(Value::Func(FnSpec::Table { .. }))));

    // table name matching is case-insensitive like Project::table
    p.comp_mut(id).unwrap().table_links.insert("T".into(), "T_LIN".into());
    let r = p.resolve_choice_params(0);
    assert_eq!(pts_of(r.comp(id).unwrap().params.get("T").unwrap()), expect);
}

#[test]
fn project_without_links_or_parameterized_choices_is_borrowed() {
    let mut p = Project::default();
    th_temperature(&mut p);
    assert!(matches!(p.resolve_choice_params(0), Cow::Borrowed(_)));
}

#[test]
fn unknown_or_non_1d_table_link_leaves_the_attribute_alone() {
    let mut p = Project::default();
    p.tables.push(
        TableAsset::new_2d(
            "map2d",
            TableAxis { name: "a".into(), unit: "".into(), coords: vec![0.0, 1.0] },
            TableAxis { name: "b".into(), unit: "".into(), coords: vec![0.0, 1.0] },
            vec![1.0, 2.0, 3.0, 4.0],
            "",
            TableInterp::Linear,
            TableExtrap::Clamp,
        )
        .unwrap(),
    );
    let id = th_temperature(&mut p);
    let before = p.comp(id).unwrap().params.get("T").cloned().unwrap();
    {
        let c = p.comp_mut(id).unwrap();
        c.table_links.insert("T".into(), "does_not_exist".into());
    }
    let r = p.resolve_choice_params(0);
    assert_eq!(r.comp(id).unwrap().params.get("T"), Some(&before), "missing table: attribute unchanged");
    p.comp_mut(id).unwrap().table_links.insert("T".into(), "map2d".into());
    let r = p.resolve_choice_params(0);
    assert_eq!(
        r.comp(id).unwrap().params.get("T"),
        Some(&before),
        "2D table cannot drive a curve: attribute unchanged"
    );
}

#[test]
fn akima_table_link_is_resampled_and_matches_the_table_at_the_knots() {
    let xs: Vec<f64> = (0..=8).map(|k| k as f64).collect();
    let ys: Vec<f64> = xs.iter().map(|x| x.sin()).collect();
    let mut p = Project::default();
    p.tables.push(
        TableAsset::new_1d("t_akima", "t", "s", xs.clone(), ys.clone(), "-", TableInterp::Akima, TableExtrap::Clamp)
            .unwrap(),
    );
    let id = th_temperature(&mut p);
    p.comp_mut(id).unwrap().table_links.insert("T".into(), "t_akima".into());

    let r = p.resolve_choice_params(0);
    let pts = pts_of(r.comp(id).unwrap().params.get("T").unwrap());
    assert!(pts.len() > xs.len(), "an Akima table is resampled, not copied: {} points", pts.len());
    assert!(pts.len() <= 513, "resampling is capped (512 intervals): {} points", pts.len());
    assert!(pts.windows(2).all(|w| w[1][0] > w[0][0]), "x must ascend strictly");
    assert!(
        (pts[0][0] - 0.0).abs() < 1e-12 && (pts[pts.len() - 1][0] - 8.0).abs() < 1e-12,
        "curve spans the table axis"
    );

    let t = p.table("t_akima").unwrap();
    // sample points are values of the table's own interpolation
    for q in &pts {
        let y = t.eval_1d(q[0]).unwrap();
        assert!((q[1] - y).abs() < 1e-12, "x = {}: curve {} vs table {y}", q[0], q[1]);
    }
    // knots are reproduced
    for (x, y) in xs.iter().zip(&ys) {
        let v = pl(&pts, *x);
        assert!((v - y).abs() < 1e-9, "knot x = {x}: curve {v} vs data {y}");
    }
    // between the samples: linear-interpolation error of a cubic spline, h = 8/72, |s''| ≲ 1.5 -> h² · 1.5 / 8 ≈ 2.3e-3
    for k in 0..=800 {
        let x = 8.0 * k as f64 / 800.0;
        let d = (pl(&pts, x) - t.eval_1d(x).unwrap()).abs();
        assert!(d < 5e-3, "x = {x}: piecewise linear curve differs from the table by {d}");
    }
}

#[test]
fn pchip_table_link_keeps_its_shape_and_the_point_cap() {
    // 100 knots (cap case): monotone smoothed step 0 -> 1
    let xs: Vec<f64> = (0..100).map(|k| k as f64 * 0.1).collect();
    let ys: Vec<f64> = xs
        .iter()
        .map(|&x| {
            if x < 4.0 {
                0.0
            } else if x < 6.0 {
                (x - 4.0) / 2.0
            } else {
                1.0
            }
        })
        .collect();
    let mut p = Project::default();
    p.tables.push(
        TableAsset::new_1d("t_pchip", "t", "s", xs, ys, "-", TableInterp::MonotonicCubic, TableExtrap::Clamp).unwrap(),
    );
    let id = th_temperature(&mut p);
    p.comp_mut(id).unwrap().table_links.insert("T".into(), "t_pchip".into());

    let r = p.resolve_choice_params(0);
    let pts = pts_of(r.comp(id).unwrap().params.get("T").unwrap());
    assert!(pts.len() <= 513, "resampling is capped: {} points", pts.len());
    assert!(pts.len() >= 400, "100 knots are resampled finely: {} points", pts.len());
    for w in pts.windows(2) {
        assert!(w[1][1] >= w[0][1] - 1e-12, "PCHIP of monotone data must stay monotone: {:?} -> {:?}", w[0], w[1]);
    }
    for q in &pts {
        assert!(q[1] >= -1e-12 && q[1] <= 1.0 + 1e-12, "overshoot of monotone data at x = {}: {}", q[0], q[1]);
    }
}

#[test]
fn el_solenoid_lut_attribute_naming_a_2d_table_becomes_lut_json() {
    let i_grid = vec![0.0, 1.0, 2.0];
    let x_grid = vec![0.0, 0.005];
    // values[i * ny + j], ny = 2
    let vals = vec![0.0, 0.0, 0.01, 0.02, 0.015, 0.03];
    let mut p = Project::default();
    p.tables.push(
        TableAsset::new_2d(
            "psi_tbl",
            TableAxis { name: "i".into(), unit: "A".into(), coords: i_grid.clone() },
            TableAxis { name: "x".into(), unit: "m".into(), coords: x_grid.clone() },
            vals.clone(),
            "Wb",
            TableInterp::Linear,
            TableExtrap::Clamp,
        )
        .unwrap(),
    );
    p.tables.push(
        TableAsset::new_1d(
            "one_d",
            "t",
            "s",
            vec![0.0, 1.0],
            vec![0.0, 1.0],
            "",
            TableInterp::Linear,
            TableExtrap::Clamp,
        )
        .unwrap(),
    );
    let id = p.add("el_solenoid", [0.0, 0.0]);
    p.set(id, "psi_lut", Value::Text("psi_tbl".into()));
    p.set(id, "force_lut", Value::Text("PSI_TBL".into()));

    let r = p.resolve_choice_params(0);
    for key in ["psi_lut", "force_lut"] {
        let Some(Value::Text(s)) = r.comp(id).unwrap().params.get(key) else { panic!("{key} is not text") };
        let j: Json = serde_json::from_str(s).unwrap_or_else(|e| panic!("{key}: {e}: {s}"));
        let nums = |k: &str| -> Vec<f64> {
            j[k].as_array().unwrap_or_else(|| panic!("{key}: no {k}")).iter().map(|v| v.as_f64().unwrap()).collect()
        };
        assert_eq!(nums("i_grid"), i_grid, "{key}: i_grid is axis 0");
        assert_eq!(nums("x_grid"), x_grid, "{key}: x_grid is axis 1");
        assert_eq!(nums("vals"), vals, "{key}: vals are the row-major table values");
    }
    // the stored attribute still names the table
    assert_eq!(p.comp(id).unwrap().params.get("psi_lut"), Some(&Value::Text("psi_tbl".into())));

    // a 1D table cannot be a flux LUT, and plain text (LUT JSON typed by hand) is left alone
    p.set(id, "psi_lut", Value::Text("one_d".into()));
    p.set(id, "force_lut", Value::Text("{\"i_grid\":[0],\"x_grid\":[0],\"vals\":[0]}".into()));
    let r = p.resolve_choice_params(0);
    assert_eq!(r.comp(id).unwrap().params.get("psi_lut"), Some(&Value::Text("one_d".into())));
    assert_eq!(
        r.comp(id).unwrap().params.get("force_lut"),
        Some(&Value::Text("{\"i_grid\":[0],\"x_grid\":[0],\"vals\":[0]}".into()))
    );
}
