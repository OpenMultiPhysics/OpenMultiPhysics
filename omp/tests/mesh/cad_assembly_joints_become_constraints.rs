//! A mechanical assembly made in CAD becomes bodies and constraints that are wired to the right parts.
//!
//! Interface A of a joint is the part that moves, B the part it is based on. Checked:
//! 1. which component each kind of CAD joint becomes, and that the model check has no errors;
//! 2. joint limits and motors act in the direction that they have in the design, whichever part was picked first;
//! 3. gears (ω_B/ω_A = ∓r_A/r_B), rack and pinion (v = ω·r) and screws (v = ω·p/2π) in a run;
//! 4. a sub-assembly that is placed twice gets its own joints in each place, and its loose parts stay with it;
//! 5. a STEP assembly is held together until its contents are unlocked;
//! 6. a CAD parameter moves the joints that depend on it.

use crate::common::{assert_abs_below, assert_rel_below};
use omp::geom::CadDocument;
use omp::geom::solidcraft_bridge::convert_cad_document_with_notes;
use omp::geom::sync::sync_cad_documents_for_case;
use omp::model::{Component, Project, Value};
use crate::common::run_case;
use omp::run::CaseResult;
use omp::validate::validate;
use serde_json::{Value as Json, json};
use solidcraft_embed::SolidCraftHost;
use std::sync::atomic::AtomicBool;

type V3 = [f64; 3];

const Z: V3 = [0.0, 0.0, 1.0];

fn exec(host: &mut SolidCraftHost, command: &str, params: Json) -> Json {
    host.execute(command, params.clone()).unwrap_or_else(|e| panic!("{command} {params}: {e}"))
}

fn part(host: &mut SolidCraftHost, name: &str, solid: &str, mut shape: Json) {
    exec(host, "component.create", json!({ "name": name }));
    shape["operation"] = json!("new");
    shape["body_name"] = json!(format!("{name} body"));
    exec(host, solid, shape);
    exec(host, "component.activate", json!({ "component": "root" }));
}

fn block(host: &mut SolidCraftHost, name: &str, center: V3, size: V3) {
    let shape = json!({ "length": size[0], "width": size[1], "height": size[2], "center": center });
    part(host, name, "solid.box", shape);
}

fn disc(host: &mut SolidCraftHost, name: &str, base: V3, radius: f64) {
    part(host, name, "solid.cylinder", json!({ "radius": radius, "height": 8, "base": base }));
}

/// A joint of `kind` at `point` (mm) about `axis`; its id.
fn joint(host: &mut SolidCraftHost, kind: &str, name: &str, parts: [&str; 2], point: V3, axis: V3) -> u64 {
    let side = |part: &str| json!({ "occurrence": part, "point": point, "z": axis });
    let made = json!({ "type": kind, "name": name, "flip": true, "a": side(parts[0]), "b": side(parts[1]), "quiet": true });
    exec(host, "joint.create", made)["joint"].as_u64().expect("joint id")
}

fn document(host: &mut SolidCraftHost) -> CadDocument {
    CadDocument {
        id: "asm".into(),
        name: "asm".into(),
        design_json: host.to_design_json().expect("design"),
        default_material_id: Some("steel".into()),
        ..Default::default()
    }
}

/// The model of a design, which must pass the model check, and the notes about what was left out.
fn convert(doc: &CadDocument) -> (Project, Vec<String>) {
    let (p, notes) = convert_cad_document_with_notes(doc, &Project::default()).expect("convert");
    let errors: Vec<_> = validate(&p).into_iter().filter(|i| i.error).collect();
    assert!(errors.is_empty(), "{errors:?}");
    (p, notes)
}

fn model(host: &mut SolidCraftHost) -> Project {
    let (p, notes) = convert(&document(host));
    assert!(notes.is_empty(), "{notes:?}");
    p
}

fn named<'a>(p: &'a Project, name: &str) -> &'a Component {
    p.components.iter().find(|c| c.name == name).unwrap_or_else(|| {
        panic!("no '{name}' in {:?}", p.components.iter().map(|c| (&c.kind, &c.name)).collect::<Vec<_>>())
    })
}

/// The component that `interface` of component `name` is connected to.
fn wired(p: &Project, name: &str, interface: &str) -> String {
    let id = named(p, name).id;
    p.connections
        .iter()
        .find_map(|k| {
            let other = if k.a.comp == id && k.a.interface == interface {
                k.b.comp
            } else if k.b.comp == id && k.b.interface == interface {
                k.a.comp
            } else {
                return None;
            };
            p.comp(other).map(|c| c.name.clone())
        })
        .unwrap_or_else(|| panic!("'{name}' has nothing on {interface}"))
}

fn is_fixed(p: &Project, name: &str) -> bool {
    matches!(named(p, name).params.get("fixed"), Some(Value::Bool(true)))
}

fn spin(p: &mut Project, body: &str, w: V3) {
    let id = named(p, body).id;
    p.set(id, "angvel", Value::Vec3(w));
}

fn run(p: &mut Project, gravity: V3, t_end: f64, dt: f64) -> CaseResult {
    p.study.gravity = gravity;
    p.study.t_end = t_end;
    p.study.dt = dt;
    let r = run_case(p, 0, &AtomicBool::new(false), &mut |_| {});
    assert!(r.error.is_none(), "{:?}", r.error);
    r
}

fn channel<'a>(r: &'a CaseResult, comp: &str, name: &str) -> &'a [f64] {
    let i = r.channels.iter().position(|c| c.comp == comp && c.name == name);
    &r.data[i.unwrap_or_else(|| panic!("no channel {comp}: {name}"))]
}

fn last(r: &CaseResult, comp: &str, name: &str) -> f64 {
    *channel(r, comp, name).last().expect("samples")
}

/// Base (grounded) and an arm, joined at (20, 0, 15) mm about -y.
fn base_and_arm(kind: &str, extra: Json) -> SolidCraftHost {
    let mut h = SolidCraftHost::new("asm");
    block(&mut h, "Base", [0.0; 3], [40.0, 40.0, 20.0]);
    block(&mut h, "Arm", [60.0, 0.0, 20.0], [100.0, 20.0, 10.0]);
    let side = |part: &str| json!({ "occurrence": part, "point": [20, 0, 15], "z": [0, -1, 0] });
    let mut made =
        json!({ "type": kind, "name": "J", "flip": true, "a": side("Base:1"), "b": side("Arm:1"), "quiet": true });
    for (k, v) in extra.as_object().expect("object") {
        made[k] = v.clone();
    }
    exec(&mut h, "joint.create", made);
    h
}

#[test]
fn each_kind_of_cad_joint_becomes_its_constraint_on_the_right_parts() {
    for (cad, kind) in [
        ("rigid", "fixed_joint"),
        ("revolute", "revolute"),
        ("slider", "prismatic"),
        ("cylindrical", "cylindrical"),
        ("pin_slot", "rev_trans"),
        ("planar", "planar"),
        ("ball", "spherical"),
        ("parallel", "parallel"),
        ("point_on_plane", "point_plane"),
    ] {
        let p = model(&mut base_and_arm(cad, json!({})));
        assert_eq!(named(&p, "J").kind, kind, "{cad}");
        assert_eq!(wired(&p, "J", "A"), "Arm body", "{cad}: the part that moves");
        assert_eq!(wired(&p, "J", "B"), "Base body", "{cad}: the part it is based on");
        assert!(is_fixed(&p, "Base body") && !is_fixed(&p, "Arm body"), "{cad}");
    }
    // an angle that no constraint can hold is left out and said
    let (p, notes) = convert(&document(&mut base_and_arm("angle", json!({ "angle": "30 deg" }))));
    assert!(p.components.iter().all(|c| c.kind == "body"));
    assert_eq!(notes.len(), 1, "{notes:?}");
}

#[test]
fn joint_limits_act_in_the_direction_of_the_design() {
    // the arm hangs on a horizontal pin and may turn from -30° to 90° about -y, up being positive
    let mut h = base_and_arm("revolute", json!({}));
    exec(&mut h, "joint.limits", json!({ "joint": "J", "min": "-30 deg", "max": "90 deg" }));
    let mut p = model(&mut h);
    let r = run(&mut p, [0.0, 0.0, -9.81], 2.0, 2e-4);
    let turned = last(&r, "Arm body", "orientation pitch (Y)");
    assert_abs_below(turned, 30.0, 1.0, "arm falls to its stop at 30° below the horizontal [°]");

    let mut h = base_and_arm("slider", json!({}));
    exec(&mut h, "joint.limits", json!({ "joint": "J", "min": "-5", "max": "25" }));
    let p = model(&mut h);
    // along -y: -5 mm is y = +5 mm, 25 mm is y = -25 mm
    for (g, stop) in [(9.81, 0.005), (-9.81, -0.025)] {
        let r = run(&mut p.clone(), [0.0, g, 0.0], 1.0, 2e-4);
        let y = channel(&r, "Arm body", "position y");
        let moved = last(&r, "Arm body", "position y") - y[0];
        assert_abs_below(moved, stop, 2e-4, "joint stops at the limit position [m]");
    }
}

#[test]
fn a_motor_turns_the_second_part_whichever_part_is_fixed() {
    for (parts, sign) in [(["Base:1", "Rotor:1"], 1.0), (["Rotor:1", "Base:1"], -1.0)] {
        let mut h = SolidCraftHost::new("asm");
        block(&mut h, "Base", [0.0, 0.0, -20.0], [200.0, 60.0, 10.0]);
        disc(&mut h, "Rotor", [0.0; 3], 18.0);
        let id = joint(&mut h, "revolute", "J", parts, [0.0; 3], Z);
        let mut doc = document(&mut h);
        let motor = json!({ "kind": "Rotational", "mode": "Speed", "value": 2.0 });
        doc.joint_motors.insert(id, serde_json::from_value(motor).expect("motor"));
        let (mut p, _) = convert(&doc);
        let r = run(&mut p, [0.0; 3], 0.1, 1e-3);
        let w = last(&r, "Rotor body", "angular velocity z");
        assert_abs_below(w, sign * 2.0, 1e-6, &format!("{parts:?}: angular velocity [rad/s]"));
    }
}

#[test]
fn gears_racks_and_screws_keep_their_ratio() {
    // radii 20 and 40 mm; `reverse` turns the sense around
    for (internal, reverse, ratio) in [(false, false, -0.5), (true, false, 0.5), (false, true, 0.5)] {
        let mut h = SolidCraftHost::new("asm");
        block(&mut h, "Base", [0.0, 0.0, -20.0], [200.0, 60.0, 10.0]);
        let (dx, z) = if internal { (20.0, 30.0) } else { (60.0, 0.0) };
        disc(&mut h, "Small", [0.0; 3], 18.0);
        disc(&mut h, "Large", [dx, 0.0, z], 38.0);
        let a = joint(&mut h, "revolute", "J1", ["Base:1", "Small:1"], [0.0; 3], Z);
        let b = joint(&mut h, "revolute", "J2", ["Base:1", "Large:1"], [dx, 0.0, 0.0], Z);
        exec(&mut h, "joint.gear", json!({ "a": a, "b": b, "ra": 20, "rb": 40, "internal": internal, "reverse": reverse }));
        let mut p = model(&mut h);
        // meshing teeth turn about the joints' own shafts, not about the body origins (both at the design origin);
        // outer teeth that would turn both the same way can't mesh, so the joints are linked instead
        let kind = |k: &str| p.components.iter().find(|c| c.kind == k);
        if internal || !reverse {
            let gear = kind("gear_3d").expect("a gear_3d");
            assert_eq!(gear.params.get("shafts"), Some(&Value::Choice("Absolute points".into())));
            assert_eq!(gear.params.get("pos_b"), Some(&Value::Vec3([dx / 1000.0, 0.0, 0.0])));
        } else {
            assert!(kind("gear_3d").is_none() && kind("mimic_joint").is_some(), "outer gears turning the same way");
        }
        spin(&mut p, "Small body", [0.0, 0.0, 10.0]);
        let r = run(&mut p, [0.0; 3], 0.5, 2e-4);
        let got = last(&r, "Large body", "angular velocity z") / last(&r, "Small body", "angular velocity z");
        assert_rel_below(got, ratio, 1e-3, &format!("internal {internal}, reverse {reverse}: angular velocity ratio"));
    }
    for (side, reverse, radius) in [(-1.0, false, 0.02), (1.0, false, 0.02), (-1.0, true, -0.02)] {
        let mut h = SolidCraftHost::new("asm");
        block(&mut h, "Base", [0.0, 0.0, -20.0], [200.0, 60.0, 10.0]);
        disc(&mut h, "Pinion", [0.0; 3], 18.0);
        block(&mut h, "Rack", [0.0, side * 25.0, 4.0], [150.0, 10.0, 8.0]);
        let a = joint(&mut h, "revolute", "J1", ["Base:1", "Pinion:1"], [0.0; 3], Z);
        let b = joint(&mut h, "slider", "J2", ["Base:1", "Rack:1"], [0.0, side * 25.0, 0.0], [1.0, 0.0, 0.0]);
        exec(&mut h, "joint.rack_pinion", json!({ "a": a, "b": b, "radius": 20, "reverse": reverse }));
        let mut p = model(&mut h);
        spin(&mut p, "Pinion body", [0.0, 0.0, 10.0]);
        let r = run(&mut p, [0.0; 3], 0.1, 2e-4);
        let got = last(&r, "Rack body", "velocity x") / last(&r, "Pinion body", "angular velocity z");
        assert_rel_below(
            got,
            radius,
            2e-3,
            &format!("side {side}, reverse {reverse}: rack speed per pinion angle [m/rad]"),
        );
    }
    let mut h = SolidCraftHost::new("asm");
    block(&mut h, "Base", [0.0, 0.0, -20.0], [60.0, 60.0, 10.0]);
    block(&mut h, "Nut", [0.0, 0.0, 20.0], [30.0, 30.0, 10.0]);
    let id = joint(&mut h, "cylindrical", "J", ["Base:1", "Nut:1"], [0.0; 3], Z);
    exec(&mut h, "joint.screw", json!({ "joint": id, "pitch": 5 }));
    let mut p = model(&mut h);
    let r = run(&mut p, [0.0, 0.0, -9.81], 0.2, 1e-4);
    let lead = last(&r, "Nut body", "velocity z") / last(&r, "Nut body", "angular velocity z");
    assert_rel_below(lead, 0.005 / std::f64::consts::TAU, 1e-3, "screw lead [m/rad]");
}

/// Base, and the sub-assembly Unit (house, rotor on a pin, loose lid) twice: `Unit:1` mounted, `Unit:2` on a rail.
fn two_units() -> SolidCraftHost {
    let mut h = SolidCraftHost::new("asm");
    block(&mut h, "Base", [0.0, 0.0, -20.0], [300.0, 60.0, 10.0]);
    exec(&mut h, "component.create", json!({ "name": "Unit" }));
    for (name, at, size) in [
        ("House", [0.0, 0.0, 0.0], [30.0, 30.0, 10.0]),
        ("Rotor", [0.0, 0.0, 20.0], [40.0, 5.0, 5.0]),
        ("Lid", [0.0, 0.0, -8.0], [30.0, 30.0, 4.0]),
    ] {
        exec(&mut h, "component.create", json!({ "name": name, "parent": "Unit" }));
        let shape = json!({
            "length": size[0], "width": size[1], "height": size[2], "center": at,
            "operation": "new", "body_name": name
        });
        exec(&mut h, "solid.box", shape);
        exec(&mut h, "component.activate", json!({ "component": "Unit" }));
    }
    joint(&mut h, "revolute", "Spin", ["House:1", "Rotor:1"], [0.0, 0.0, 10.0], Z);
    exec(&mut h, "component.activate", json!({ "component": "root" }));
    exec(&mut h, "occurrence.copy", json!({ "component": "Unit", "translate": [100, 0, 0] }));
    h
}

#[test]
fn each_placement_of_a_sub_assembly_has_its_own_joints() {
    let mut h = two_units();
    joint(&mut h, "slider", "Rail", ["Base:1", "Unit:2"], [100.0, 0.0, -15.0], [1.0, 0.0, 0.0]);
    joint(&mut h, "rigid", "Mount", ["Base:1", "Unit:1"], [0.0, 0.0, -15.0], Z);
    let p = model(&mut h);
    let count = |kind: &str| p.components.iter().filter(|c| c.kind == kind).count();
    assert_eq!((count("body"), count("revolute"), count("prismatic"), count("fixed_joint")), (7, 2, 1, 3));

    let second = wired(&p, "Rail", "A");
    assert!(second.contains("Unit:2"), "{second}");
    assert_eq!(wired(&p, "Rail", "B"), "Base body");
    assert_eq!(wired(&p, "Mount", "A"), "House");
    for c in p.components.iter().filter(|c| c.kind == "revolute") {
        let (moves, base) = (wired(&p, &c.name, "A"), wired(&p, &c.name, "B"));
        assert!(moves.starts_with("Rotor") && base.starts_with("House"), "{}: {moves} on {base}", c.name);
        assert_eq!(moves.contains("Unit:2"), base.contains("Unit:2"), "{}: both in one placement", c.name);
    }
}

#[test]
fn a_step_assembly_moves_after_its_contents_are_unlocked() {
    let dir = std::env::temp_dir().join(format!("omp_step_asm_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let file = dir.join("units.step");
    let path = file.to_string_lossy().into_owned();
    two_units().export_step(&path).expect("export");
    let mut h = SolidCraftHost::new("asm");
    let imported = h.import_step(&path);
    let _ = std::fs::remove_dir_all(&dir);
    imported.expect("import");
    assert_eq!(h.bodies_si().len(), 7);

    let all_fixed = |p: &Project| p.components.iter().all(|c| c.kind == "body" && is_fixed(p, &c.name));
    let (p, notes) = convert(&document(&mut h));
    assert!(all_fixed(&p));
    assert_eq!(notes.len(), 1, "{notes:?}");

    // a joint between parts that are held together can't move, which is said once
    joint(&mut h, "revolute", "Spin", ["House:1", "Rotor:1"], [0.0, 0.0, 10.0], Z);
    let (p, notes) = convert(&document(&mut h));
    assert!(all_fixed(&p));
    assert_eq!(notes.iter().filter(|n| n.contains("Spin")).count(), 1, "{notes:?}");

    let top = h.components().iter().find(|c| c.parent == 0).expect("imported component").name.clone();
    exec(&mut h, "component.unlock", json!({ "component": top }));
    let p = model(&mut h);
    assert_eq!(p.components.iter().filter(|c| c.kind == "revolute").count(), 2);
    for c in p.components.iter().filter(|c| c.kind == "body") {
        assert_eq!(is_fixed(&p, &c.name), !c.name.starts_with("Rotor"), "{}", c.name);
    }
}

#[test]
fn a_cad_parameter_moves_the_joint_that_depends_on_it() {
    let mut h = SolidCraftHost::new("asm");
    h.add_parameter("arm", "60 mm", "mm", "").expect("parameter");
    block(&mut h, "Base", [0.0, 0.0, -20.0], [200.0, 60.0, 10.0]);
    part(&mut h, "Arm", "solid.box", json!({ "length": "arm", "width": 10, "height": 10, "corner": [0, -5, -5] }));
    part(&mut h, "Tip", "solid.box", json!({ "length": 20, "width": 10, "height": 10, "corner": ["arm", -5, -5] }));
    joint(&mut h, "revolute", "J1", ["Base:1", "Arm:1"], [0.0; 3], Z);
    let side = |part: &str| json!({ "occurrence": part, "face": [60, 0, 0] });
    exec(&mut h, "joint.create", json!({ "type": "revolute", "name": "J2", "a": side("Arm:1"), "b": side("Tip:1"), "quiet": true }));

    let doc = document(&mut h);
    let (mut p, _) = convert(&doc);
    if p.cad_documents.is_empty() {
        p.cad_documents.push(doc);
    }
    let x = |p: &Project| match named(p, "J2").params.get("pos") {
        Some(Value::Vec3(v)) => v[0],
        other => panic!("{other:?}"),
    };
    assert!(p.cases.has_param("arm"), "the parameter of the design is a parameter of the cases");
    assert_abs_below(x(&p), 0.06, 1e-9, "x(&p)");
    for param in p.cases.params.iter_mut().filter(|c| c.name == "arm") {
        param.values.fill(0.09);
    }
    sync_cad_documents_for_case(&mut p, 0).expect("sync");
    assert_abs_below(x(&p), 0.09, 1e-9, "x(&p)");
}
