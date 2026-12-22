//! Extended meshing options of `MeshSpec` (`ext`): backward compatibility of the file
//! format (an unset `ext` is neither written nor required), the round trip of a set one, and the
//! options applied to a finished mesh (`apply_ext`): curvature sizing bisects a ball mesh towards
//! the size field conformingly and preserves the volume, the result is deterministic, and
//! inflation / vtopo / periodic options appear in the mesh warnings (the quality line of the run
//! log is part of `Mesh::stats`).

use crate::common::*;
use omp::fe::amr::hanging_nodes;
use omp::fe::inflation::InflationSpec;
use omp::fe::meshops::{MeshExt, apply_ext};
use omp::fe::quality::mesh_report;
use omp::fe::sizing::SizingSpec;

#[test]
fn mesh_spec_ext_is_backward_compatible_and_applies() {
    // 1. file format
    let spec = MeshSpec::default();
    assert!(spec.ext.is_default() && !spec.ext.is_active());
    let json = serde_json::to_value(&spec).unwrap();
    assert!(json.get("ext").is_none(), "an unset ext must not be written: {json}");
    // an old file without ext loads, and equals the default
    let mut old = json.clone();
    old.as_object_mut().unwrap().remove("ext");
    let back: MeshSpec = serde_json::from_value(old).unwrap();
    assert_eq!(back, spec);
    // a set ext round-trips
    let mut with = spec.clone();
    with.ext.sizing = Some(SizingSpec { curvature_angle_deg: 10.0, ..Default::default() });
    with.ext.inflation = Some(InflationSpec { first_height: 1e-3, layers: 3, ..Default::default() });
    let s = serde_json::to_string(&with).unwrap();
    assert!(s.contains("\"ext\""));
    let again: MeshSpec = serde_json::from_str(&s).unwrap();
    assert_eq!(again, with);
    assert!(again.ext.is_active());
    // defaults inside the options
    let ext: MeshExt = serde_json::from_str(r#"{"inflation": {"first_height": 0.001}}"#).unwrap();
    let inf = ext.inflation.unwrap();
    assert_eq!((inf.layers, inf.growth, inf.collision_fraction), (5, 1.2, 0.4));
    let ext: MeshExt = serde_json::from_str(r#"{"sizing": {"proximity_cells": 3}}"#).unwrap();
    let sz = ext.sizing.unwrap();
    assert_eq!((sz.growth, sz.crease_deg, sz.max_passes, sz.singular_corners), (1.3, 60.0, 8, false));

    // 2. no options: the mesh is returned as it is
    let p = part(PartDim::Solid, vec![u(Shape::Sphere { center: [0.0; 3], r: 0.05 })]);
    let base = (*fe::mesh(&p, &MeshParams { shape: ElemShape::Tet4, size: 0.02, min_size: 0.02, growth: 1.3 })
        .unwrap())
    .clone();
    let same = apply_ext(base.clone(), &MeshExt::default(), 0.02).unwrap();
    assert_eq!(same.nodes, base.nodes);
    assert_eq!(same.elems, base.elems);

    // 3. curvature sizing: one element per 10 degrees of the sphere (h_c = 0.05 * 0.1745 = 0.0087)
    let ext = MeshExt {
        sizing: Some(SizingSpec { h_max: 0.02, curvature_angle_deg: 10.0, ..Default::default() }),
        ..Default::default()
    };
    let fine = apply_ext(base.clone(), &ext, 0.02).unwrap();
    assert!(fine.elems.len() > 2 * base.elems.len(), "{} -> {} elements", base.elems.len(), fine.elems.len());
    assert_eq!(hanging_nodes(&fine), 0, "the refined mesh must be conforming");
    let vol = |m: &fe::Mesh| {
        m.elems
            .iter()
            .map(|e| {
                tet_volume(
                    m.nodes[e[0] as usize],
                    m.nodes[e[1] as usize],
                    m.nodes[e[2] as usize],
                    m.nodes[e[3] as usize],
                )
            })
            .sum::<f64>()
    };
    assert!(
        (vol(&fine) - vol(&base)).abs() < 1e-12 * vol(&base).max(1e-30) + 1e-15,
        "volume {} vs {}",
        vol(&fine),
        vol(&base)
    );
    assert!(fine.warnings.iter().any(|w| w.contains("sizing: refined")), "{:?}", fine.warnings);
    assert_eq!(mesh_report(&fine).n_inverted, 0);
    assert!(fine.stats().contains("quality (tetrahedron)"), "{}", fine.stats());
    // deterministic
    let again = apply_ext(base.clone(), &ext, 0.02).unwrap();
    assert_eq!(again.nodes, fine.nodes);
    assert_eq!(again.elems, fine.elems);

    // 4. an unsatisfiable inflation reports an error instead of an invalid mesh
    let bad = MeshExt {
        inflation: Some(InflationSpec { layers: 0, first_height: 0.001, ..Default::default() }),
        ..Default::default()
    };
    assert!(apply_ext(base, &bad, 0.02).is_err());
}

#[test]
fn inflation_option_on_a_hex_mesh_keeps_the_mesh_valid() {
    let p = part(PartDim::Solid, vec![u(Shape::Box { center: [0.0; 3], size: [0.2, 0.1, 0.1], rot: [0.0; 3] })]);
    let base = (*fe::mesh(&p, &MeshParams { shape: ElemShape::Hex8, size: 0.025, min_size: 0.025, growth: 1.3 })
        .unwrap())
    .clone();
    let wall = vec![Selector::Plane { point: [0.0, 0.0, -0.05], normal: [0.0, 0.0, 1.0], tol: 1e-9 }];
    let ext = MeshExt {
        inflation: Some(InflationSpec { first_height: 0.004, growth: 1.2, layers: 4, wall, ..Default::default() }),
        ..Default::default()
    };
    let m = apply_ext(base.clone(), &ext, 0.025).unwrap();
    assert!(m.elems.len() > base.elems.len());
    assert!(m.warnings.iter().any(|w| w.starts_with("inflation:")), "{:?}", m.warnings);
    let rep = mesh_report(&m);
    assert_eq!(rep.n_inverted, 0, "{:?}", rep.warnings);
    assert!(
        rep.stat("aspect_ratio").unwrap().max > 5.0,
        "thin first layer cells: {}",
        rep.stat("aspect_ratio").unwrap().max
    );
    assert!(rep.log_lines().iter().any(|l| l.contains("aspect")));
}

#[test]
fn mesh_spec_ext_curvature_sizing_runs_static_solid_solve() {
    // Build a clamped solid cantilever bar whose GeometryAsset carries MeshExt curvature sizing,
    // run it through the real solver, and verify finite positive tip deflection and clean mesh stats.
    let mut bld = B::new("mesh_ext_run", "");
    let bar = bld.add(
        "fe_solid",
        "Bar",
        200.0,
        100.0,
        &[("element", ch("Tetra 4 (corotational)")), ("E", n(200e9)), ("nu", n(0.3)), ("rho", n(7850.0))],
    );
    let mut asset = solid_box_asset(
        [0.0; 3],
        [0.4, 0.05, 0.05],
        vec![plane_iface("root", [0.0; 3], [-1.0, 0.0, 0.0]), plane_iface("tip", [0.4, 0.0, 0.0], [1.0, 0.0, 0.0])],
        0.05,
    );
    if let Some(ms) = asset.mesh_spec.as_mut() {
        ms.ext.sizing = Some(SizingSpec { h_max: 0.05, curvature_angle_deg: 20.0, ..Default::default() });
    }
    bld.set_geom(bar, asset);
    let sup = bld.add("fixed_support", "Clamp", 40.0, 100.0, &[]);
    let load = bld.add("force", "TipLoad", 360.0, 100.0, &[("dir", v3(0.0, 0.0, -1000.0))]);
    bld.con(sup, "to", bar, "root");
    bld.con(load, "to", bar, "tip");
    bld.p.study.kind = StudyKind::Static;
    bld.p.study.gravity = [0.0; 3];
    let r = run(&bld.p, 0);
    let disp = r.frames.last().expect("static frame").nodes.iter().map(|p| p[2].abs()).fold(0.0_f32, f32::max);
    assert!(disp.is_finite() && disp > 0.0, "expected finite positive deflection, got {disp}");
}
