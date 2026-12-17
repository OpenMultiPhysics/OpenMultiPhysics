//! A CAD document and the model made from it stay consistent.
//!
//! Analytic references (SI units):
//! 1. **Conversion of features to CAD:** a plate `0.1 x 0.1 x 0.02 m` cut by a box turned 45° about z has the same
//!    volume before and after. A box `L x 0.05 x 0.04 m` with `L = 200 mm = 20 cm = 0.2 m` has `V = 4.0e-4 m^3` for
//!    every unit, and the parameter is exposed as `0.2 m`.
//! 2. **Physics per body:** steel S355 (`7850 kg/m^3`) and aluminium 6061-T6 (`2700 kg/m^3`) bodies of
//!    `0.05 x 0.02 x 0.01 m` (`V = 1.0e-5 m^3`) weigh `0.0785 kg` and `0.027 kg`.
//! 3. **Links:** renaming a body keeps its geometry and physics, and a geometry turned into CAD keeps its component.

use crate::common::{assert_rel_close, validation_errors};
use omp::geom::eval::{empty_env, eval_preview};
use omp::geom::solidcraft_bridge::{
    collect_cad_document_params, convert_cad_document_to_project, geom_asset_to_cad_document, link_converted_asset,
    sync_cad_document_bodies,
};
use omp::geom::{
    BodyPhysics, BoolOpOrMod, CadDocument, GeomDim, GeomFeature, GeomOp, GeometryAsset, ParamEnv, ParamNum, v3_num,
};
use omp::model::{Project, Value};
use omp_cad::{JointMotorKind, JointMotorSpec};
use serde_json::json;
use solidcraft_embed::SolidCraftHost;
use std::collections::BTreeMap;

fn feature(id: u32, op: BoolOpOrMod, shape: GeomOp) -> GeomFeature {
    GeomFeature { id, name: format!("f{id}"), enabled: true, op, region: None, shape }
}

fn solid(features: Vec<GeomFeature>) -> GeometryAsset {
    GeometryAsset { id: 1, name: "Part".into(), dim: GeomDim::D3, features, ..Default::default() }
}

fn box_op(center: [f64; 3], size: [ParamNum; 3], rot_z_deg: f64) -> GeomOp {
    GeomOp::Box { center: v3_num(center), size, rot_deg: v3_num([0.0, 0.0, rot_z_deg]) }
}

fn slotted_plate() -> GeometryAsset {
    solid(vec![
        feature(1, BoolOpOrMod::Union, box_op([0.0; 3], v3_num([0.1, 0.1, 0.02]), 0.0)),
        feature(2, BoolOpOrMod::Subtract, box_op([0.04, 0.04, 0.0], v3_num([0.06, 0.02, 0.04]), 45.0)),
    ])
}

fn beam() -> GeometryAsset {
    let size = [ParamNum::expr("L"), ParamNum::num(0.05), ParamNum::num(0.04)];
    solid(vec![feature(1, BoolOpOrMod::Union, box_op([0.0; 3], size, 0.0))])
}

fn cad_volume(doc: &CadDocument) -> f64 {
    let mut host = SolidCraftHost::from_design_json(&doc.design_json).expect("design");
    host.bodies_si().iter().map(|b| b.volume_m3).sum()
}

fn add_box(host: &mut SolidCraftHost, name: &str, size_mm: [f64; 3], corner_mm: [f64; 3]) {
    let [length, width, height] = size_mm;
    let params = json!({
        "length": length, "width": width, "height": height, "corner": corner_mm, "operation": "new", "body_name": name
    });
    host.execute("solid.box", params).expect("solid.box");
}

#[test]
fn features_keep_their_volume_in_cad_for_rotated_cuts_and_every_length_unit() {
    let plate = slotted_plate();
    let native = eval_preview(&plate, &empty_env(), None).expect("preview").props.volume;
    let doc = geom_asset_to_cad_document(&plate, &empty_env()).expect("plate to CAD");
    assert_rel_close(cad_volume(&doc), native, 1e-5, "volume of the plate with a turned slot");

    for (value, unit) in [(200.0, "mm"), (20.0, "cm"), (0.2, "m"), (0.2, "")] {
        let env: ParamEnv = BTreeMap::from([("L".to_string(), (value, unit.to_string()))]);
        let doc = geom_asset_to_cad_document(&beam(), &env).expect("beam to CAD");
        assert_rel_close(cad_volume(&doc), 4.0e-4, 1e-6, &format!("volume for L = {value} {unit}"));
        let mut p = Project::default();
        p.add_cad_document(doc);
        let params = collect_cad_document_params(&p);
        let l = params.iter().find(|x| x.0 == "L").expect("L is a parameter of the design");
        assert_rel_close(l.1, 0.2, 1e-9, &format!("exposed L for {value} {unit}"));
        assert_eq!(l.2, "m");
    }

    let zero: ParamEnv = BTreeMap::from([("L".to_string(), (0.0, "m".to_string()))]);
    assert!(geom_asset_to_cad_document(&beam(), &zero).is_err(), "a box without length is refused");
}

#[test]
fn bodies_keep_their_own_physics_in_the_model_and_when_renamed() {
    let mut host = SolidCraftHost::new("Two bodies");
    add_box(&mut host, "Frame", [50.0, 20.0, 10.0], [0.0; 3]);
    add_box(&mut host, "Arm", [50.0, 20.0, 10.0], [100.0, 0.0, 0.0]);
    let mut p = Project::default();
    let id = p.add_cad_document(CadDocument {
        name: "Two bodies".into(),
        design_json: host.to_design_json().expect("design"),
        default_material_id: Some("steel_s355".into()),
        body_physics: BTreeMap::from([
            ("Frame".to_string(), BodyPhysics { fixed: Some(true), ..Default::default() }),
            ("Arm".to_string(), BodyPhysics { material_id: Some("al_6061_t6".into()), ..Default::default() }),
        ]),
        ..Default::default()
    });
    let bodies = host.bodies_si();
    let ids = sync_cad_document_bodies(&mut p, &id, &bodies);
    assert_eq!(ids.len(), 2);

    let model = convert_cad_document_to_project(p.cad_document(&id).expect("document"), &p).expect("model");
    for (name, mass, fixed) in [("Frame", 0.0785, true), ("Arm", 0.027, false)] {
        let c = model.components.iter().find(|c| c.name == name).unwrap_or_else(|| panic!("no component {name}"));
        let Some(Value::Num(m)) = c.params.get("mass") else { panic!("{name} has no mass") };
        assert_rel_close(*m, mass, 1e-3, &format!("mass of {name}"));
        assert_eq!(matches!(c.params.get("fixed"), Some(Value::Bool(true))), fixed, "{name} fixed");
    }

    // the same two bodies, one with a new name
    let mut renamed = bodies;
    renamed.iter_mut().find(|b| b.name == "Arm").expect("Arm").name = "Lever".into();
    assert_eq!(sync_cad_document_bodies(&mut p, &id, &renamed), ids, "a renamed body keeps its geometry");
    assert_eq!(p.geometries.len(), 2);
    let doc = p.cad_document(&id).expect("document");
    assert_eq!(doc.body_material("Lever"), Some("al_6061_t6"));
    assert!(!doc.body_physics.contains_key("Arm"));
}

#[test]
fn geometry_turned_into_cad_keeps_its_component() {
    let mut p = Project::default();
    let comp = p.add("body", [0.0, 0.0]);
    let asset = match p.comp(comp).and_then(|c| c.geom.as_ref()).map(|g| g.asset_id) {
        Some(id) => id,
        None => {
            let id = p.add_geometry(slotted_plate());
            p.bind_geometry(comp, id, None, None);
            id
        }
    };
    p.geometry_mut(asset).expect("geometry").features = slotted_plate().features;
    let n = p.geometries.len();

    let doc = geom_asset_to_cad_document(p.geometry(asset).expect("geometry"), &empty_env()).expect("to CAD");
    let mut host = SolidCraftHost::from_design_json(&doc.design_json).expect("design");
    let id = p.add_cad_document(doc);
    let (bodies, sketches) = (host.bodies_si(), host.sketch_areas_si());
    link_converted_asset(&mut p, asset, &id, &bodies, &sketches, &empty_env()).expect("link");
    sync_cad_document_bodies(&mut p, &id, &bodies);

    assert_eq!(p.geometries.len(), n, "no second geometry for the same body");
    assert_eq!(p.comp(comp).and_then(|c| c.geom.as_ref()).map(|g| g.asset_id), Some(asset));
    let source = p.geometry(asset).and_then(|g| g.cad_source.as_ref()).expect("linked to the design");
    assert_eq!(source.doc_id, id);
}

#[test]
fn cad_component_with_two_bodies_moves_as_one_on_its_motorized_hinge() {
    let mut host = SolidCraftHost::new("Hinge");
    let run = |host: &mut SolidCraftHost, cmd: &str, params| {
        host.execute(cmd, params).unwrap_or_else(|e| panic!("{cmd}: {e}"));
    };
    run(&mut host, "component.create", json!({ "name": "Base", "grounded": true }));
    add_box(&mut host, "BaseBody", [40.0, 40.0, 20.0], [0.0; 3]);
    run(&mut host, "component.activate", json!({ "component": "root" }));
    run(&mut host, "component.create", json!({ "name": "Arm", "grounded": false }));
    add_box(&mut host, "ArmBody", [100.0, 20.0, 20.0], [40.0, 0.0, 0.0]);
    add_box(&mut host, "Weight", [20.0, 20.0, 20.0], [200.0, 0.0, 0.0]);
    run(&mut host, "component.activate", json!({ "component": "root" }));
    let at = |occurrence: &str| json!({ "occurrence": occurrence, "point": [40, 0, 10], "z": [0, 1, 0] });
    let joint = json!({
        "type": "revolute", "name": "Hinge", "flip": true, "a": at("Base"), "b": at("Arm"), "quiet": true
    });
    run(&mut host, "joint.create", joint);
    let joint_id = host.joints_si()[0].id;

    let motor = JointMotorSpec { kind: JointMotorKind::Rotational, mode: "Speed".into(), value: 2.5 };
    let doc = CadDocument {
        id: "hinge".into(),
        name: "Hinge".into(),
        design_json: host.to_design_json().expect("design"),
        default_material_id: Some("steel_s355".into()),
        joint_motors: BTreeMap::from([(joint_id, motor)]),
        ..Default::default()
    };
    let mut p = Project::default();
    p.add_cad_document(doc.clone());
    let model = convert_cad_document_to_project(&doc, &p).expect("model");

    let count = |kind: &str| model.components.iter().filter(|c| c.kind == kind).count();
    assert_eq!(count("body"), 3);
    assert_eq!(count("revolute"), 1);
    assert_eq!(count("motor_rot"), 1);
    assert_eq!(count("fixed_joint"), 1, "the two bodies of the arm are joined");
    assert_eq!(model.components.len(), 6, "nothing else is added");
    let errors = validation_errors(&model);
    assert!(errors.is_empty(), "the converted model can run: {errors:?}");
}
