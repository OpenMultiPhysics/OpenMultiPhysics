//! The parametric CAD tools (`cad_*`, the B-rep tools excluded) called as an agent calls them: typical arguments,
//! bad arguments with the error text, and a measured quantity against a closed form.
//!
//! References (open textbook geometry and mechanics):
//! - A box a x b x c has volume abc, surface area 2(ab + bc + ca), mass rho V (default density 7850 kg/m^3), and its
//!   bounding box is centred on the origin. A through hole of radius r in a plate of thickness t removes
//!   pi r^2 t; the tool evaluates a tessellated solid, so the circle is an inscribed polygon: the removed volume lies
//!   0 to 2 % below the exact one for the default tessellation (a regular n-gon holds a fraction sin(2pi/n)/(2pi/n) of
//!   the circle).
//! - Two boxes at a centre distance d along x with half widths h1 and h2 are apart by d - h1 - h2 (clearance) or overlap
//!   by h1 + h2 - d in x (overlap volume = depth x shared y extent x shared z extent).
//! - Spatial Gruebler-Kutzbach mobility M = 6 n - (constraints removed) for n moving bodies: a fixed joint removes 6 and
//!   a revolute joint 5, so ground - fixed - base - revolute - arm has M = 6 x 2 - 6 - 5 = 1.
//! - Library material al_6061_t6 has rho = 2700 kg/m^3 (the tool reports it), so the 1 dm^3 plate weighs 2.7 kg.
//! - STL stores single precision floats, so a re-imported bounding box agrees to 1e-6 m.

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

fn json_of(l: &Local, tool: &str, args: Value) -> Value {
    let t = ok(l, tool, args);
    serde_json::from_str(&t).unwrap_or_else(|e| panic!("{tool}: not JSON ({e}): {t}"))
}

fn close(a: f64, b: f64, rel: f64) -> bool {
    (a - b).abs() <= rel * a.abs().max(b.abs()).max(1e-300)
}

const A: f64 = 0.2;
const B: f64 = 0.1;
const T: f64 = 0.05;

fn plate(l: &Local) {
    ok(l, "new_model", json!({"name": "cad"}));
    ok(l, "cad_add_feature", json!({"kind": "Box", "name": "blk", "part": "base", "params": {"size": [A, B, T]}}));
}

#[test]
fn features_report_volume_mass_and_bounding_box() {
    let l = Local::new();
    ok(&l, "new_model", json!({"name": "cad"}));
    let r = json_of(
        &l,
        "cad_add_feature",
        json!({"kind": "Box", "name": "blk", "part": "base", "params": {"size": [A, B, T]}}),
    );
    let (vol, mass) = (r["mass_props"]["volume"].as_f64().unwrap(), r["mass_props"]["mass"].as_f64().unwrap());
    assert!(close(vol, A * B * T, 1e-9), "volume {vol}");
    assert!(close(mass, 7850.0 * A * B * T, 1e-9), "mass {mass}");
    assert!(close(r["mass_props"]["surface_area"].as_f64().unwrap(), 2.0 * (A * B + B * T + T * A), 1e-9));
    assert_eq!((r["face_count"].as_u64(), r["edge_count"].as_u64()), (Some(6), Some(12)));
    for (k, half) in [(0, A / 2.0), (1, B / 2.0), (2, T / 2.0)] {
        assert!(
            close(r["bbox"]["max"][k].as_f64().unwrap(), half, 1e-9)
                && close(r["bbox"]["min"][k].as_f64().unwrap(), -half, 1e-9),
            "bbox {k}: {}",
            r["bbox"]
        );
    }

    // a through hole (Cut of a cylinder of radius 10 mm through the 50 mm thickness)
    let rad = 0.01;
    let h = json_of(
        &l,
        "cad_add_feature",
        json!({"kind": "Cylinder", "name": "hole", "op": "Cut", "part": "base", "params": {"radius": rad, "height": 0.2, "center": [0, 0, 0]}}),
    );
    let removed = A * B * T - h["mass_props"]["volume"].as_f64().unwrap();
    let exact = std::f64::consts::PI * rad * rad * T;
    assert!(removed <= exact * (1.0 + 1e-6) && removed >= 0.98 * exact, "removed {removed} vs pi r^2 t = {exact}");
    assert!(close(
        h["mass_props"]["mass"].as_f64().unwrap(),
        7850.0 * h["mass_props"]["volume"].as_f64().unwrap(),
        1e-9
    ));
    assert_eq!(h["face_count"].as_u64(), Some(7), "the hole adds its wall");
    // the bounding box does not change by a hole inside the plate
    assert!(close(h["bbox"]["max"][0].as_f64().unwrap(), A / 2.0, 1e-9));

    // suppress / enable the hole: the plate comes back exactly and the hole again
    let s = json_of(&l, "cad_edit_feature", json!({"part": "base", "feature_id": 2, "suppressed": true}));
    assert!(close(s["mass_props"]["volume"].as_f64().unwrap(), A * B * T, 1e-9) && s["suppressed"] == true, "{s}");
    let e = json_of(&l, "cad_edit_feature", json!({"part": "base", "feature_id": 2, "enabled": true}));
    assert!(
        close(e["mass_props"]["volume"].as_f64().unwrap(), h["mass_props"]["volume"].as_f64().unwrap(), 1e-12),
        "{e}"
    );
    // patching a parameter of the first feature (the plate gets twice as long) changes the volume as the formula says
    let p = json_of(
        &l,
        "cad_edit_feature",
        json!({"part": "base", "feature_id": 1, "params": {"size": [{"Value": 2.0 * A}, {"Value": B}, {"Value": T}]}}),
    );
    let want = 2.0 * A * B * T - removed;
    assert!(close(p["mass_props"]["volume"].as_f64().unwrap(), want, 1e-6), "{} vs {want}", p["mass_props"]["volume"]);
    assert!(close(p["bbox"]["max"][0].as_f64().unwrap(), A, 1e-9));
    // deleting the hole leaves the long plate
    let d = json_of(&l, "cad_delete_feature", json!({"part": "base", "feature_id": 2}));
    assert_eq!(d["remaining_features"].as_u64(), Some(1));
    let asm = json_of(&l, "cad_get_assembly", json!({"include_mass_props": true, "include_sketch_entities": false}));
    assert!(close(asm["parts"][0]["mass_props"]["volume"].as_f64().unwrap(), 2.0 * A * B * T, 1e-9), "{asm}");

    // bad arguments say what to do
    let e = call(&l, "cad_add_feature", json!({"kind": "Bogus"})).unwrap_err();
    assert!(e.contains("unknown CAD feature kind 'bogus'") && e.contains("Extrude") && e.contains("Cylinder"), "{e}");
    let e = call(
        &l,
        "cad_add_feature",
        json!({"kind": "Box", "part": "base", "params": {"size": [0.1, 0.1, 0.1], "width": 0.2}}),
    )
    .unwrap_err();
    assert!(
        e.contains("unknown parameter 'width'")
            && e.contains("accepted params:")
            && e.contains("size")
            && e.contains("center"),
        "{e}"
    );
    let e = call(
        &l,
        "cad_add_feature",
        json!({"kind": "Cylinder", "part": "base", "params": {"diameter": 0.02, "extra": 1}}),
    )
    .unwrap_err();
    assert!(
        e.contains("unknown parameters 'diameter', 'extra'")
            && e.contains("accepted params:")
            && e.contains("radius")
            && e.contains("height"),
        "{e}"
    );
    let e =
        call(&l, "cad_edit_feature", json!({"part": "base", "feature_id": 1, "params": {"bogus": 1.0}})).unwrap_err();
    assert!(e.contains("unknown parameter 'bogus'") && e.contains("accepted params:") && e.contains("size"), "{e}");
    let asm_after =
        json_of(&l, "cad_get_assembly", json!({"include_mass_props": false, "include_sketch_entities": false}));
    assert_eq!(
        asm_after["parts"][0]["features"].as_array().unwrap().len(),
        1,
        "rejected feature calls must not add features"
    );
    let e = call(&l, "cad_edit_feature", json!({"part": "base", "feature_id": 99, "suppressed": true})).unwrap_err();
    assert!(e.contains("has no feature #99") && e.contains("#1 (blk)"), "{e}");
    let e = call(&l, "cad_delete_feature", json!({"part": "base", "feature_id": 99})).unwrap_err();
    assert!(e.contains("99"), "{e}");
    let e = call(&l, "cad_add_feature", json!({})).unwrap_err();
    assert!(e.contains("missing required argument 'kind'"), "{e}");
}

#[test]
fn instances_interference_joints_and_conversion() {
    let l = Local::new();
    plate(&l);
    // the arm is 0.1 x 0.05 x 0.05
    ok(
        &l,
        "cad_add_feature",
        json!({"kind": "Box", "name": "b", "part": "arm", "params": {"size": [0.1, 0.05, 0.05]}}),
    );
    let list = json_of(&l, "cad_list_assemblies", json!({}));
    assert_eq!(list["count"], 1);
    assert_eq!(list["assemblies"][0]["part_count"], 2);
    assert_eq!(list["assemblies"][0]["instance_count"], 2);

    // apart: centre distance 0.3, half widths 0.1 and 0.05 -> clearance 0.15 m
    ok(&l, "cad_set_instance_transform", json!({"instance": "arm", "pos": [0.3, 0.0, 0.0]}));
    let m = json_of(&l, "cad_measure_interference", json!({}));
    assert_eq!(m["intersecting_count"], 0);
    assert!(close(m["min_clearance_m"].as_f64().unwrap(), 0.15, 1e-9), "{m}");
    // overlapping: centre distance 0.08 -> 0.1 + 0.05 - 0.08 = 0.07 m deep, y overlap 0.05, z overlap 0.05
    let moved = json_of(
        &l,
        "cad_set_instance_transform",
        json!({"instance": "arm", "pos": [-0.22, 0.0, 0.0], "relative": true}),
    );
    assert!(close(moved["pos"][0].as_f64().unwrap(), 0.08, 1e-9), "relative move: {moved}");
    let m = json_of(&l, "cad_measure_interference", json!({"only_intersecting": true}));
    assert_eq!(m["intersecting_count"], 1);
    let ov = m["pairs"][0]["overlap_volume_est"].as_f64().unwrap();
    assert!(close(ov, 0.07 * 0.05 * 0.05, 1e-2), "overlap volume {ov} vs {}", 0.07 * 0.05 * 0.05);
    assert!(m["pairs"][0]["intersects"] == true);

    // a rotation about z by 90 degrees: quaternion [w, x, y, z] = [cos 45, 0, 0, sin 45]
    let rot = json_of(
        &l,
        "cad_set_instance_transform",
        json!({"instance": "arm", "pos": [0.0, 0.0, 0.0], "rot_deg": [0, 0, 90]}),
    );
    let h = std::f64::consts::FRAC_1_SQRT_2;
    assert!(
        close(rot["quat"][0].as_f64().unwrap(), h, 1e-9) && close(rot["quat"][3].as_f64().unwrap(), h, 1e-9),
        "{rot}"
    );
    let e = call(&l, "cad_set_instance_transform", json!({"instance": "zzz", "pos": [0, 0, 0]})).unwrap_err();
    assert!(e.contains("no instance 'zzz'") && e.contains("instances: base, arm"), "{e}");

    // joints: ground - base fixed, base - arm revolute about z at x = 0.1
    ok(&l, "cad_set_instance_transform", json!({"instance": "arm", "pos": [0.15, 0.0, 0.0], "rot_deg": [0, 0, 0]}));
    let j1 = json_of(&l, "cad_define_joint", json!({"kind": "Fixed", "part_a": "ground", "part_b": "base"}));
    assert_eq!((j1["dof_removed"].as_u64(), j1["omp_kind"].as_str()), (Some(6), Some("fixed_joint")));
    let j2 = json_of(
        &l,
        "cad_define_joint",
        json!({"kind": "Revolute", "part_a": "base", "part_b": "arm", "frame_origin": [0.1, 0.0, 0.0], "axis": [0, 0, 1], "limits": [-1.0, 1.0]}),
    );
    assert_eq!((j2["dof_removed"].as_u64(), j2["omp_kind"].as_str()), (Some(5), Some("revolute")));
    let mig = json_of(&l, "cad_migrate_assembly_joints", json!({}));
    assert_eq!(mig["grubler_dof"], 1, "6 x 2 bodies - 6 - 5: {mig}");
    assert_eq!(mig["over_constrained"], false);
    assert_eq!(mig["mappings"][1]["params"]["limits"], true);
    let e = call(&l, "cad_define_joint", json!({"kind": "Wobble", "part_b": "arm"})).unwrap_err();
    assert!(e.contains("unknown joint kind 'wobble'") && e.contains("Revolute") && e.contains("Generic6Dof"), "{e}");
    let e = call(&l, "cad_define_joint", json!({"kind": "Revolute", "part_b": "zzz"})).unwrap_err();
    assert!(e.contains("unknown instance part_b 'zzz'") && e.contains("base, arm"), "{e}");

    // the conversion keeps the CAD masses: rho V of each box, and the joints
    let c = json_of(&l, "cad_convert_to_model", json!({}));
    assert_eq!((c["bodies_created"].as_u64(), c["joints_created"].as_u64()), (Some(2), Some(2)), "{c}");
    assert_eq!(c["grubler_dof"], 1);
    let s = ok(&l, "model_summary", json!({}));
    assert!(
        s.contains("base [body]") && s.contains("mass=7.85") && s.contains("arm [body]") && s.contains("mass=1.9625"),
        "{s}"
    );
    assert!(s.contains("[revolute]") && s.contains("[fixed_joint]"), "{s}");
}

#[test]
fn material_parameters_export_and_import() {
    let l = Local::new();
    plate(&l);
    let m = json_of(&l, "cad_assign_material", json!({"material": "al_6061_t6", "part": "base"}));
    assert!(close(m["rho_kg_m3"].as_f64().unwrap(), 2700.0, 1e-12), "{m}");
    let asm = json_of(&l, "cad_get_assembly", json!({"include_mass_props": true, "include_sketch_entities": false}));
    let part = &asm["parts"][0];
    assert_eq!(part["material_id"], "al_6061_t6");
    // mass = rho V with the material of the library, not the default steel
    assert!(close(part["mass_props"]["mass"].as_f64().unwrap(), 2700.0 * A * B * T, 1e-9), "{}", part["mass_props"]);
    let e = call(&l, "cad_assign_material", json!({"material": "unobtainium", "part": "base"})).unwrap_err();
    assert!(
        e.contains("unknown material 'unobtainium'") && e.contains("steel_s355") && e.contains("al_6061_t6"),
        "{e}"
    );

    // an exposed parameter becomes a case parameter with its unit
    let x = json_of(
        &l,
        "cad_expose_parameter",
        json!({"part": "base", "param_name": "w", "value": 0.2, "min": 0.1, "max": 0.3}),
    );
    assert_eq!((x["exposed_name"].as_str(), x["unit"].as_str()), (Some("w"), Some("m")));
    assert!(ok(&l, "model_summary", json!({})).contains("case param w [m]: 0.2"));

    // STL export: 12 triangles per box, 84 + 50 bytes per triangle in the binary format; import gives the box back
    let dir = std::env::temp_dir().join(format!("omp_mcp_cad_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("plate.stl");
    let x = json_of(&l, "cad_export", json!({"path": path.display().to_string(), "part": "base"}));
    assert_eq!(x["tris"], 12);
    assert_eq!(std::fs::metadata(&path).unwrap().len(), 84 + 50 * 12);
    let fresh = Local::new();
    let imp = json_of(&fresh, "cad_import_assembly", json!({"path": path.display().to_string(), "fixed": true}));
    for (k, half) in [(0, A / 2.0), (1, B / 2.0), (2, T / 2.0)] {
        assert!(
            (imp["bbox"]["max"][k].as_f64().unwrap() - half).abs() < 1e-6
                && (imp["bbox"]["min"][k].as_f64().unwrap() + half).abs() < 1e-6,
            "{}",
            imp["bbox"]
        );
    }
    assert_eq!(imp["instances"][0]["fixed"], true);
    let e = call(&fresh, "cad_import_assembly", json!({"path": dir.join("missing.stl").display().to_string()}))
        .unwrap_err();
    assert!(e.contains("file not found"), "{e}");
    let e = call(&l, "cad_export", json!({"path": dir.join("plate.xyz").display().to_string()})).unwrap_err();
    assert!(e.contains("unsupported cad_export format") && e.contains("stl"), "{e}");
    // SolidCraft-backed CAD parts now carry native B-rep geometry and export valid STEP files.
    let step_path = dir.join("plate.step");
    let stp = json_of(&l, "cad_export", json!({"path": step_path.display().to_string()}));
    assert_eq!(stp["format"], "step", "{stp}");
    assert!(stp["bytes"].as_u64().unwrap_or(0) > 100, "{stp}");
    let step_text = std::fs::read_to_string(&step_path).unwrap();
    assert!(step_text.contains("ISO-10303-21"), "STEP export must be ISO-10303-21");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn sketches_and_constraints_solve_with_a_residual() {
    let l = Local::new();
    ok(&l, "new_model", json!({"name": "sk"}));
    // a closed rectangle is one loop; an open line is none
    let r = json_of(
        &l,
        "cad_create_sketch",
        json!({"name": "outline", "plane": "XY", "entities": [{"type": "rect", "x": 0, "y": 0, "w": 0.2, "h": 0.1}]}),
    );
    assert_eq!((r["entity_count"].as_u64(), r["closed_loops"].as_u64()), (Some(1), Some(1)), "{r}");
    let line = json_of(
        &l,
        "cad_create_sketch",
        json!({"name": "line", "entities": [{"type": "line", "x1": 0.0, "y1": 0.0, "x2": 0.1, "y2": 0.02}]}),
    );
    assert_eq!(line["closed_loops"], 0);
    let sid = line["sketch_id"].as_u64().unwrap();
    // two sketches on the part: the id is required
    let e =
        call(&l, "cad_sketch_constraint", json!({"constraints": [{"type": "Horizontal", "entity": 1}]})).unwrap_err();
    assert!(e.contains("multiple sketches") && e.contains("sketch_id"), "{e}");
    // In SolidCraft, a line starting at (0, 0) auto-snaps to the fixed sketch origin (1 coincident
    // constraint + Horizontal + Length = 3 constraints, 0 remaining DOF, converged).
    let s = json_of(
        &l,
        "cad_sketch_constraint",
        json!({"sketch_id": sid, "constraints": [{"type": "Horizontal", "entity": 1}, {"type": "Length", "entity": 1, "value": 0.1}]}),
    );
    let rep = &s["solve_report"];
    assert_eq!(s["constraints_added"], 2);
    assert_eq!(rep["converged"], true, "{s}");
    assert_eq!(
        (rep["n_vars"].as_u64(), rep["n_equations"].as_u64(), rep["degrees_of_freedom"].as_u64()),
        (Some(6), Some(3), Some(0)),
        "{s}"
    );
    assert!(rep["residual_norm"].as_f64().unwrap() < 1e-8, "{s}");
    let e =
        call(&l, "cad_sketch_constraint", json!({"sketch_id": sid, "constraints": [{"type": "Wobble", "entity": 1}]}))
            .unwrap_err();
    assert!(e.contains("unknown constraint type 'wobble'") && e.contains("Horizontal"), "{e}");
    let e = call(&l, "cad_sketch_constraint", json!({"sketch_id": sid, "constraints": [{"type": "Horizontal"}]}))
        .unwrap_err();
    assert!(e.contains("missing integer") && e.contains("'entity'"), "{e}");
    let e = call(&l, "cad_create_sketch", json!({"entities": [{"type": "blob"}]})).unwrap_err();
    assert!(e.contains("unknown sketch entity type 'blob'") && e.contains("rect"), "{e}");
}

#[test]
fn kit_assets_insert_with_a_physics_report() {
    let l = Local::new();
    ok(&l, "new_model", json!({"name": "kit"}));
    let all = json_of(&l, "cad_list_kit_assets", json!({}));
    let ids = |v: &Value| -> Vec<String> {
        v["assets"].as_array().unwrap().iter().map(|a| a["id"].as_str().unwrap().to_string()).collect()
    };
    let (all_ids, comp) = (ids(&all), ids(&json_of(&l, "cad_list_kit_assets", json!({"category": "components"}))));
    assert!(all_ids.contains(&"hmi_pedestal".to_string()) && comp.contains(&"hmi_pedestal".to_string()));
    assert!(
        !comp.is_empty() && comp.len() < all_ids.len() && comp.iter().all(|c| all_ids.contains(c)),
        "a category is a subset"
    );
    let plc = ids(&json_of(&l, "cad_list_kit_assets", json!({"plc_ready_only": true})));
    assert!(plc.iter().all(|c| all_ids.contains(c)) && !plc.is_empty());

    let ins = json_of(&l, "cad_insert_parametric_asset", json!({"asset_id": "hmi_pedestal", "pos": [1.0, 2.0, 0.0]}));
    assert_eq!(ins["assembly"], "hmi_pedestal");
    assert_eq!(ins["instances"], 4);
    // the report: mass of the parts against the target of the asset, no overlaps, standing on the floor
    let rep =
        json_of(&l, "cad_asset_physics_report", json!({"assembly": "hmi_pedestal", "include_hookup_markdown": false}));
    let r = &rep["report"];
    let masses: f64 = r["body_masses_kg"].as_array().unwrap().iter().map(|m| m[1].as_f64().unwrap()).sum();
    assert!(close(masses, r["total_mass_kg"].as_f64().unwrap(), 1e-9), "body masses add up to the total: {r}");
    assert!(
        r["mass_rel_err"].as_f64().unwrap() < 0.05,
        "mass {} vs target {}",
        r["total_mass_kg"],
        r["target_mass_kg"]
    );
    assert_eq!(r["interference_count"], 0);
    assert!(r["lowest_z_m"].as_f64().unwrap().abs() < 1e-6, "{r}");
    assert_eq!(r["meets_criteria"], true);
    // parametric sizing: the column is a tube of constant section, so its mass is linear in the height and the top of the
    // pedestal stays a constant distance above the column end
    let at = |h: f64| {
        let r = json_of(
            &l,
            "cad_asset_physics_report",
            json!({"asset_id": "hmi_pedestal", "params": {"pedestal_height": h}, "include_hookup_markdown": false}),
        );
        let col = r["report"]["body_masses_kg"].as_array().unwrap().iter().find(|m| m[0] == "column_tube").unwrap()[1]
            .as_f64()
            .unwrap();
        (col, r["report"]["bbox_max_m"][2].as_f64().unwrap() - h)
    };
    let ((m_lo, top_lo), (m_mid, top_mid), (m_hi, top_hi)) = (at(1.0), at(1.25), at(1.4));
    assert!(m_lo < m_mid && m_mid < m_hi);
    assert!(
        close(m_mid, m_lo + (m_hi - m_lo) * (1.25 - 1.0) / (1.4 - 1.0), 1e-6),
        "column mass {m_lo}, {m_mid}, {m_hi} is not linear in the height"
    );
    assert!((top_lo - top_mid).abs() < 1e-9 && (top_hi - top_mid).abs() < 1e-9, "{top_lo} {top_mid} {top_hi}");

    let e = call(&l, "cad_insert_parametric_asset", json!({"asset_id": "nope"})).unwrap_err();
    assert!(e.contains("unknown kit asset 'nope'") && e.contains("hmi_pedestal"), "{e}");
    let e = call(&l, "cad_insert_parametric_asset", json!({})).unwrap_err();
    assert!(e.contains("missing required argument 'asset_id'"), "{e}");

    // an unobstructed cable between two points is straight: length |end - start|
    let c = json_of(
        &l,
        "cad_route_cable",
        json!({"start_pos": [3.0, 0.0, 1.0], "end_pos": [4.0, 0.0, 1.0], "add_to_assembly": false}),
    );
    assert!(close(c["length_m"].as_f64().unwrap(), 1.0, 1e-2), "{c}");
    assert_eq!((c["bend_radius_ok"].as_bool(), c["clearance_ok"].as_bool()), (Some(true), Some(true)));
    let e = call(&l, "cad_route_cable", json!({"start_pos": [0, 0, 0]})).unwrap_err();
    assert!(e.contains("missing required argument 'end_pos'"), "{e}");
}
