//! End to end through the JSON tool layer (`map_field`, `field_calculator`, `vortex_cores`,
//! `probe_line`, `diff_cases`) on ASCII VTU files, including the VTU round trip.
//!
//! References: T = 2 + x - 3y + z/2 (|grad T| = sqrt(10.25)); solid-body rotation u = (-2y, 2x, 0)
//! has Q = 4 everywhere; the integral of a linear field along a line is L (f(a) + f(b)) / 2.

use crate::util::*;
use omp::post3d::tools;
use omp::post3d::vtu::{read_vtu_file, write_vtu};
use serde_json::{Value, json};

fn parse(s: Result<String, String>) -> Value {
    serde_json::from_str(&s.unwrap()).unwrap()
}

#[test]
fn vtu_roundtrip_and_all_tools() {
    let dir = std::env::temp_dir().join(format!("omp_post3d_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = |n: &str| dir.join(n).to_string_lossy().to_string();
    let (a, b) = (mesh_a(), mesh_b());
    let ta = nodal(&a, lin);
    let tb = nodal(&b, lin);
    let u: Vec<V3> = a.nodes.iter().map(|p| [-2.0 * p[1], 2.0 * p[0], 0.0]).collect();
    let (pa, pb, pout) = (path("a.vtu"), path("b.vtu"), path("mapped.vtu"));
    std::fs::write(&pa, write_vtu(&a, &[("T".into(), ta.clone())], &[("u".into(), u)], &[])).unwrap();
    std::fs::write(&pb, write_vtu(&b, &[("T".into(), tb.clone())], &[], &[])).unwrap();

    // round trip is exact
    let back = read_vtu_file(&pa).unwrap();
    assert_eq!(back.mesh.nodes, a.nodes);
    assert_eq!(back.mesh.tets, a.tets);
    assert_eq!(back.point_data["T"].values, ta);
    assert_eq!(back.point_data["u"].ncomp, 3);

    // map_field: conservative, writes the mapped field on the target mesh
    let j = parse(tools::map_field(
        &json!({"source": pa, "target": pb, "field": "T", "method": "conservative_l2", "output": pout}),
    ));
    assert!(j["fields"][0]["rel_conservation_error"].as_f64().unwrap() < 1e-10);
    let mapped = read_vtu_file(&pout).unwrap();
    let err = mapped.point_data["T"].values.iter().zip(&tb).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
    assert!(err < 1e-8, "mapped linear field error {err:e}");
    let j = parse(tools::map_field(&json!({"source": pa, "target": pb})));
    assert_eq!(j["fields"].as_array().unwrap().len(), 2, "T and u are mapped");
    assert!(
        tools::map_field(&json!({"source": pa, "target": pb, "method": "magic"}))
            .unwrap_err()
            .contains("unknown method")
    );
    assert!(tools::map_field(&json!({"source": path("missing.vtu"), "target": pb})).is_err());

    // field calculator
    let j = parse(tools::field_calculator(&json!({"path": pa, "expression": "mag(grad(T))", "name": "gradmag"})));
    let g = 10.25f64.sqrt();
    assert!(
        (j["stats"]["min"].as_f64().unwrap() - g).abs() < 1e-9
            && (j["stats"]["max"].as_f64().unwrap() - g).abs() < 1e-9
    );
    assert_eq!(j["type"], "scalar");
    let pcalc = path("calc.vtu");
    parse(tools::field_calculator(&json!({"path": pa, "expression": "curl(u)", "output": pcalc})));
    assert!(read_vtu_file(&pcalc).unwrap().point_data.contains_key("result"));
    assert!(
        tools::field_calculator(&json!({"path": pa, "expression": "grad(nope)"}))
            .unwrap_err()
            .contains("unknown field")
    );

    // vortex cores
    let pv = path("vortex.vtu");
    let j = parse(tools::vortex_cores(&json!({"path": pa, "velocity": "u", "output": pv})));
    assert!(
        (j["q_max"].as_f64().unwrap() - 4.0).abs() < 1e-9 && (j["lambda2_min"].as_f64().unwrap() + 4.0).abs() < 1e-9
    );
    assert_eq!(j["core_points"].as_u64().unwrap() as usize, a.n_tets());
    assert!((j["core_volume"].as_f64().unwrap() - 1.0).abs() < 1e-9);
    assert!(read_vtu_file(&pv).unwrap().cell_data.contains_key("Q"));

    // probe line
    let (p0, p1) = ([0.1, 0.2, 0.3], [0.9, 0.7, 0.8]);
    let j = parse(tools::probe_line_tool(&json!({"path": pa, "field": "T", "start": p0, "end": p1, "n": 11})));
    let len = (0.64f64 + 0.25 + 0.25).sqrt();
    let want = len * 0.5 * (lin(p0) + lin(p1));
    assert!((j["exact_integral"].as_f64().unwrap() - want).abs() < 1e-11);
    assert!((j["trapezoid_integral"].as_f64().unwrap() - want).abs() < 1e-11);
    assert_eq!(j["samples"].as_array().unwrap().len(), 11);
    // component of a vector by name
    let j = parse(tools::probe_line_tool(
        &json!({"path": pa, "field": "u.y", "start": [0.0, 0.5, 0.5], "end": [1.0, 0.5, 0.5], "n": 3, "exact": false}),
    ));
    assert!((j["max"].as_f64().unwrap() - 2.0).abs() < 1e-12 && j["min"].as_f64().unwrap().abs() < 1e-12);

    // diff cases: same linear field on different meshes -> zero; identical -> exactly zero
    let j = parse(tools::diff_cases(&json!({"a": pa, "b": pb})));
    assert_eq!(j["same_mesh"], false);
    assert!(j["fields"][0]["linf"].as_f64().unwrap() < 1e-10);
    let j = parse(tools::diff_cases(&json!({"a": pa, "b": pa})));
    assert_eq!(j["same_mesh"], true);
    assert_eq!(j["fields"][0]["linf"].as_f64().unwrap(), 0.0);

    std::fs::remove_dir_all(&dir).ok();
}
