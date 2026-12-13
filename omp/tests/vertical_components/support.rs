//! Shared test-project builder and result-query helpers for `vertical_components` tests.
#![allow(dead_code)]

use omp::library::CompDef;
use omp::model::{Component, Project, Value};
use omp::run::{CaseResult, Curve};
use std::collections::BTreeMap;

/// Builds a single-component `Project` populated with defaults from `defs` plus `overrides`.
pub fn single_comp_project(
    defs: &[CompDef],
    kind: &str,
    name: &str,
    overrides: &[(&str, Value)],
) -> Project {
    let def = defs
        .iter()
        .find(|d| d.kind == kind)
        .unwrap_or_else(|| panic!("CompDef for kind '{kind}' not found"));
    let mut params: BTreeMap<String, Value> = def
        .params
        .iter()
        .map(|p| (p.key.to_string(), p.default.clone()))
        .collect();
    for (k, v) in overrides {
        params.insert((*k).to_string(), v.clone());
    }
    let mut p = Project::default();
    p.name = format!("Test {name}");
    let id = p.next_id;
    p.next_id += 1;
    p.components.push(Component {
        id,
        kind: kind.to_string(),
        name: name.to_string(),
        pos: [120.0, 120.0],
        params,
        note: String::new(),
        legacy_fe: None,
        interface_places: BTreeMap::new(),
        size: None,
        image: None,
        units: BTreeMap::new(),
        fn_exprs: BTreeMap::new(),
        sub: None,
        geom: None,
        mag_regions: None,
        material: None,
        table_links: BTreeMap::new(),
        cad_link: None,
    });
    p
}

pub fn metric(r: &CaseResult, comp: &str, name: &str) -> f64 {
    r.metrics
        .iter()
        .find(|m| m.0 == comp && m.1 == name)
        .unwrap_or_else(|| {
            let names: Vec<&str> = r
                .metrics
                .iter()
                .filter(|m| m.0 == comp)
                .map(|m| m.1.as_str())
                .collect();
            panic!("metric '{comp}:{name}' not found (available: {names:?})")
        })
        .2
}

pub fn curve<'a>(r: &'a CaseResult, comp: &str, name: &str) -> &'a Curve {
    r.curves
        .iter()
        .find(|c| c.comp == comp && c.name == name)
        .unwrap_or_else(|| {
            let names: Vec<&str> = r
                .curves
                .iter()
                .filter(|c| c.comp == comp)
                .map(|c| c.name.as_str())
                .collect();
            panic!("curve '{comp}:{name}' not found (available: {names:?})")
        })
}

pub fn channel(r: &CaseResult, comp: &str, name: &str) -> Vec<f64> {
    let idx = r
        .channels
        .iter()
        .position(|c| c.comp == comp && c.name == name)
        .unwrap_or_else(|| {
            let names: Vec<&str> = r
                .channels
                .iter()
                .filter(|c| c.comp == comp)
                .map(|c| c.name.as_str())
                .collect();
            panic!("channel '{comp}:{name}' not found (available: {names:?})")
        });
    r.data[idx].clone()
}
