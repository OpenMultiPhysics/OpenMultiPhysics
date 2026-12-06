//! MCP geometry tool layer validation:
//! - Unknown `parse_geom_op` / selector keys are rejected with valid field lists (`add_geometry_feature`,
//!   `create_geometry`, `define_geometry_interface`).
//! - `get_geometry` exposes all features (> 6), regions, interfaces, and MeshSpec; `rename_geometry`,
//!   `duplicate_geometry`, and `delete_geometry` manage asset lifecycle cleanly.
//! - `bind_component_geometry` rejects incompatible dimensions, non-geometry component kinds,
//!   and unknown regions/profiles, and reports pruned dangling connections on rebind.
//! - `model_summary` folds untouched single-component default assets into component lines while
//!   listing customized or shared geometry assets.

use omp::mcp::tools::{Local, call_tool};
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

fn call(l: &Local, tool: &str, args: Value) -> Result<String, String> {
    call_tool(l, tool, &args, &Arc::new(AtomicBool::new(false)))
}

fn ok(l: &Local, tool: &str, args: Value) -> String {
    call(l, tool, args.clone()).unwrap_or_else(|e| panic!("{tool} {args}: {e}"))
}

fn extract_asset_id(resp: &str) -> u32 {
    let after = resp
        .split("asset_id=")
        .nth(1)
        .unwrap_or_else(|| panic!("expected asset_id= in '{resp}'"));
    let digits: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().unwrap_or_else(|_| panic!("bad asset_id in '{resp}'"))
}

#[test]
fn geom_mcp_rejects_unknown_shape_and_selector_keys() {
    let l = Local::new();
    ok(&l, "new_model", json!({"name": "GeomKeys"}));

    // Unknown key 'length' on Cylinder preset must be rejected rather than silently defaulted
    let bad_preset = call(
        &l,
        "create_geometry",
        json!({"name": "BadCyl", "dim": "3D", "preset": "Cylinder", "params": {"length": 0.5, "radius": 0.1}}),
    );
    let err_preset = bad_preset.unwrap_err();
    assert!(
        err_preset.contains("unknown") && err_preset.contains("length"),
        "expected unknown key error naming 'length', got: {err_preset}"
    );

    // Create empty 3D asset and test add_geometry_feature unknown keys
    let created = ok(&l, "create_geometry", json!({"name": "CylAsset", "dim": "3D"}));
    let aid = extract_asset_id(&created);

    let bad_feat = call(
        &l,
        "add_geometry_feature",
        json!({
            "asset": aid,
            "shape": {"type": "Cylinder", "length": 0.5, "radius": 0.1}
        }),
    );
    let err_feat = bad_feat.unwrap_err();
    assert!(
        err_feat.contains("unknown") && err_feat.contains("length"),
        "expected unknown key error on add_geometry_feature, got: {err_feat}"
    );

    let bad_box = call(
        &l,
        "add_geometry_feature",
        json!({
            "asset": aid,
            "shape": {"type": "Box", "width": 0.2}
        }),
    );
    let err_box = bad_box.unwrap_err();
    assert!(
        err_box.contains("unknown") && err_box.contains("width"),
        "expected unknown key error on Box 'width', got: {err_box}"
    );

    // Unknown selector key on define_geometry_interface
    ok(
        &l,
        "add_geometry_feature",
        json!({"asset": aid, "shape": {"type": "Cylinder", "a": [0, 0, 0], "b": [0, 0, 0.5], "radius": 0.1}}),
    );
    let bad_sel = call(
        &l,
        "define_geometry_interface",
        json!({
            "asset": aid,
            "name": "bottom",
            "selector": {"type": "Plane", "point": [0, 0, 0], "normal": [0, 0, 1], "bogus": 1.0}
        }),
    );
    let err_sel = bad_sel.unwrap_err();
    assert!(
        err_sel.contains("unknown") && err_sel.contains("bogus"),
        "expected unknown key error on selector 'bogus', got: {err_sel}"
    );
}

#[test]
fn geom_mcp_get_rename_duplicate_and_delete() {
    let l = Local::new();
    ok(&l, "new_model", json!({"name": "GeomCrud"}));

    let created = ok(
        &l,
        "create_geometry",
        json!({
            "name": "Block",
            "preset": "Box",
            "params": {"center": [0, 0, 0], "size": [0.4, 0.2, 0.1]}
        }),
    );
    let aid = extract_asset_id(&created);

    // Add 7 more features (> 6 so list_geometries hides per-feature IDs and points to get_geometry)
    for i in 1..=7 {
        ok(
            &l,
            "add_geometry_feature",
            json!({
                "asset": aid,
                "name": format!("Boss{i}"),
                "op": "Union",
                "region": if i <= 4 { "outer" } else { "core" },
                "shape": {"type": "Sphere", "center": [0.02 * i as f64, 0.0, 0.0], "radius": 0.02}
            }),
        );
    }

    let list_msg = ok(&l, "list_geometries", json!({}));
    assert!(list_msg.contains("use get_geometry"), "{list_msg}");

    let detail = ok(&l, "get_geometry", json!({"asset": aid}));
    assert!(detail.contains("8 feature(s)"), "{detail}");
    for i in 1..=7 {
        assert!(detail.contains(&format!("Boss{i}")), "get_geometry missing Boss{i}: {detail}");
    }
    assert!(detail.contains("outer") && detail.contains("core"), "{detail}");

    // rename_geometry
    let ren = ok(&l, "rename_geometry", json!({"asset": aid, "name": "MainBlock"}));
    assert!(ren.contains("MainBlock"), "{ren}");
    assert!(ok(&l, "get_geometry", json!({"asset": "MainBlock"})).contains("MainBlock"));

    // duplicate_geometry
    let dup = ok(&l, "duplicate_geometry", json!({"asset": "MainBlock", "name": "BlockCopy"}));
    let copy_id = extract_asset_id(&dup);
    assert_ne!(copy_id, aid);
    let list2 = ok(&l, "list_geometries", json!({}));
    assert!(list2.contains("MainBlock") && list2.contains("BlockCopy"), "{list2}");

    // Bind BlockCopy to a body component, then delete BlockCopy and confirm unbind + removal
    ok(&l, "add_component", json!({"kind": "body", "name": "BodyA"}));
    ok(&l, "bind_component_geometry", json!({"component": "BodyA", "asset": copy_id}));
    let del = ok(&l, "delete_geometry", json!({"asset": copy_id}));
    assert!(del.contains("deleted geometry") && del.contains("unbound 1 component"), "{del}");
    let list3 = ok(&l, "list_geometries", json!({}));
    assert!(list3.contains("MainBlock") && !list3.contains("BlockCopy"), "{list3}");
}

#[test]
fn geom_mcp_bind_validation_and_pruning_report() {
    let l = Local::new();
    ok(&l, "new_model", json!({"name": "BindChecks"}));
    ok(&l, "add_component", json!({"kind": "fe_solid", "name": "Solid1"}));
    ok(&l, "add_component", json!({"kind": "th_mass", "name": "Mass1"}));
    ok(&l, "add_component", json!({"kind": "fixed_support", "name": "Fix1"}));

    // Create a 2D asset and verify binding to 3D fe_solid fails
    let d2_id = extract_asset_id(&ok(
        &l,
        "create_geometry",
        json!({"name": "Plate2D", "dim": "2D", "preset": "Rect", "params": {"size": [0.2, 0.2]}}),
    ));
    let err_dim = call(
        &l,
        "bind_component_geometry",
        json!({"component": "Solid1", "asset": d2_id}),
    )
    .unwrap_err();
    assert!(err_dim.contains("2D") && err_dim.contains("incompatible"), "{err_dim}");

    // Component kind that does not use geometry must fail
    let d3_id = extract_asset_id(&ok(
        &l,
        "create_geometry",
        json!({"name": "MultiBox", "dim": "3D", "preset": "Box", "params": {"center": [0, 0, 0], "size": [0.2, 0.2, 0.2]}}),
    ));
    let err_kind = call(
        &l,
        "bind_component_geometry",
        json!({"component": "Mass1", "asset": d3_id}),
    )
    .unwrap_err();
    assert!(err_kind.contains("does not support geometry"), "{err_kind}");

    // Unknown region must fail
    ok(
        &l,
        "add_geometry_feature",
        json!({
            "asset": d3_id,
            "region": "core",
            "shape": {"type": "Sphere", "center": [0, 0, 0], "radius": 0.05}
        }),
    );
    let err_reg = call(
        &l,
        "bind_component_geometry",
        json!({"component": "Solid1", "asset": d3_id, "region": "missing_region"}),
    )
    .unwrap_err();
    assert!(err_reg.contains("missing_region") && err_reg.contains("core"), "{err_reg}");

    // Valid bind with interface "left", wire Fix1 -> Solid1.left, then rebind to an asset without "left"
    ok(
        &l,
        "define_geometry_interface",
        json!({
            "asset": d3_id,
            "name": "left",
            "selector": {"type": "Plane", "point": [-0.1, 0, 0], "normal": [1, 0, 0]}
        }),
    );
    ok(
        &l,
        "bind_component_geometry",
        json!({"component": "Solid1", "asset": d3_id, "region": "core"}),
    );
    ok(
        &l,
        "connect",
        json!({"a": "Fix1", "b": "Solid1", "interface_a": "to", "interface_b": "left"}),
    );

    let plain_id = extract_asset_id(&ok(
        &l,
        "create_geometry",
        json!({"name": "PlainBox", "dim": "3D", "preset": "Box"}),
    ));
    let rebind = ok(
        &l,
        "bind_component_geometry",
        json!({"component": "Solid1", "asset": plain_id}),
    );
    assert!(
        rebind.contains("removed 1 dangling connection"),
        "expected pruning report on rebind, got: {rebind}"
    );
}

#[test]
fn geom_mcp_model_summary_folds_default_assets() {
    let l = Local::new();
    ok(&l, "new_model", json!({"name": "SummaryFold"}));
    ok(&l, "add_component", json!({"kind": "body", "name": "BoxBody"}));
    ok(&l, "add_component", json!({"kind": "floor", "name": "GroundFloor"}));

    // Untouched single-component default assets must be folded into component lines
    let s1 = ok(&l, "model_summary", json!({}));
    assert!(s1.contains("geom=#1 (default)"), "{s1}");
    assert!(s1.contains("geom=#2 (default)"), "{s1}");
    assert!(s1.contains("2 untouched default asset(s) folded inline"), "{s1}");

    // Customizing asset #1 unfolds it into the geometries section while asset #2 stays folded
    ok(
        &l,
        "add_geometry_feature",
        json!({"asset": 1, "shape": {"type": "Sphere", "center": [0, 0, 0], "radius": 0.05}}),
    );
    let s2 = ok(&l, "model_summary", json!({}));
    assert!(s2.contains("1 untouched default asset(s) folded"), "{s2}");
    assert!(s2.contains("geometries (1, 1 untouched default asset(s) folded"), "{s2}");
    assert!(s2.contains("#1 '") && s2.contains("bound by #1 BoxBody"), "{s2}");
}
