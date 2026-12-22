//! Embedded CAD architecture validation tests:
//!
//! Analytic references (SI units):
//! 1. **Placed component world transforms & resolved assembly joint frames:**
//!    - Component `"Base"` (`0.04 x 0.04 x 0.02 m`, corner `[0, 0, 0]`) has centroid `[0.02, 0.02, 0.01] m`
//!      and volume `3.2e-5 m^3`.
//!    - Component `"Arm"` (`0.10 x 0.02 x 0.02 m`, corner `[0, 0, 0]`, volume `4.0e-5 m^3`) translated by
//!      `[0.20, 0.05, 0.03] m` via `occurrence.move` has world centroid `[0.25, 0.06, 0.04] m` and world
//!      bounding box `[0.20, 0.05, 0.03]..[0.30, 0.07, 0.05] m`.
//!    - A revolute joint `"HingeX"` between `"Base"` and `"Arm"` at `[0.04, 0.02, 0.01] m` along `+X`
//!      (`[1, 0, 0]`) resolves in `joints_si()` to that exact offset origin and non-Z axis, and attaches to
//!      the exact `"Base"` and `"Arm"` instance IDs in `host_to_assembly_asset` even when a third component
//!      `"Spacer"` shifts occurrence IDs away from body array indices.
//! 2. **Format 4 -> 5 migration (`omp::migrate::migrate`):**
//!    - A Format 4 project carrying an `AssemblyAsset` with embedded `solidcraft_json` (`0.08 x 0.05 x 0.02 m`,
//!      `V = 8.0e-5 m^3`), per-instance `material_override` / `physics_role` / `fixed` overrides, a joint motor,
//!      a linked `GeometryAsset`, and an unlinked legacy `GeomOp::Box` asset upgrades cleanly to `FORMAT = 5`
//!      with one first-class `CadDocument`, physics settings by body name, the motor by joint ID, linked `cad_source`, untouched
//!      legacy `GeomOp::Box`, and exact idempotency under a second `migrate()` call.
//! 3. **Persistent `GeomSelector::FaceName` & blocking lost-face validation:**
//!    - On a `0.10 x 0.06 x 0.04 m` SolidCraft box centered at the origin, the `+Z` top face lies at
//!      `z = +0.02 m` with exact area `A_top = 0.006 m^2`. Selecting it by persistent `GeomSelector::FaceName`
//!      resolves exact top-face mesh nodes and facets and passes `validate(&p)` with zero errors.
//!    - Removing that persistent face name causes `resolve_interfaces` to return zero nodes/facets (no silent
//!      spatial fallback), `check_unresolved_interfaces` to report an advisory candidate near `hint_point`,
//!      and `validate(&p)` to emit a blocking `error == true` issue.
//! 4. **Native `geom_asset_to_cad_document` conversion & auto-linked `CadDocument` parameter sweeps:**
//!    - Converting a parametric `GeomOp::Box` (`size = [L, 0.05, 0.04] m`, `L_0 = 0.20 m`) yields a SolidCraft
//!      `CadDocument` with `V_0 = 4.0e-4 m^3`; `collect_cad_document_params` exposes `"L"` in SI metres while
//!      filtering auto-dimension names (`^d[0-9]+$`), and `case_env_with_cad_params` injects `"L"` automatically.
//!    - Sweeping `CaseSetup` `"L"` from `0.20 m` to `0.50 m` via `sync_cad_documents_for_case` scales the
//!      synced `GeometryAsset` volume from `4.0e-4 m^3` to `1.0e-3 m^3` (`V_1 / V_0 = 2.5`) and steel S355
//!      (`rho = 7850 kg/m^3`) body mass from `3.14 kg` to `7.85 kg`.

use crate::common::{assert_rel_close, validation_errors};
use omp::fe::geom::{cross, norm, sub};
use omp::fe::{BFace, Mesh, Plane};
use omp::geom::eval::{check_unresolved_interfaces, empty_env, eval_preview};
use omp::geom::mesh::{mesh_asset, resolve_interfaces};
use omp::geom::solidcraft_bridge::{
    collect_cad_document_params, geom_asset_to_cad_document, host_to_assembly_asset, sync_cad_document_bodies,
};
use omp::geom::sync::{case_env_with_cad_params, sync_cad_documents_for_case, sync_geometries};
use omp::geom::{
    BoolOpOrMod, CadDocument, CadSourceRef, CadSourceTarget, GeomDim, GeomEntityKind, GeomFeature, GeomInterfaceDef,
    GeomOp, GeomRef, GeomSelector, GeometryAsset, MeshSpec, ParamNum, v2_num, v3_num,
};
use omp::library::Domain;
use omp::migrate::migrate;
use omp::model::{Case, CaseParam, FORMAT, Project, Value};
use omp::validate::validate;
use omp_cad::{JointKind, PhysicsRole};
use serde_json::json;
use solidcraft_embed::SolidCraftHost;
use std::collections::BTreeMap;

fn vec_dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

fn vec_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn facet_area(mesh: &Mesh, f: &BFace) -> f64 {
    let nc = mesh.facet_corners();
    if nc == 3 {
        let (a, b, c) =
            (mesh.nodes[f.nodes[0] as usize], mesh.nodes[f.nodes[1] as usize], mesh.nodes[f.nodes[2] as usize]);
        0.5 * norm(cross(sub(b, a), sub(c, a)))
    } else if nc == 4 {
        let (p0, p1, p2, p3) = (
            mesh.nodes[f.nodes[0] as usize],
            mesh.nodes[f.nodes[1] as usize],
            mesh.nodes[f.nodes[2] as usize],
            mesh.nodes[f.nodes[3] as usize],
        );
        0.5 * norm(cross(sub(p2, p0), sub(p3, p1)))
    } else {
        0.0
    }
}

#[test]
fn placed_component_world_transform_and_resolved_joint_frame() {
    let mut host = SolidCraftHost::new("PlacedAssembly");

    // 1. Add a leading "Spacer" component so occurrence IDs do not match 0-based body indices.
    let spacer_reply =
        host.execute("component.create", json!({ "name": "Spacer", "grounded": true })).expect("create Spacer");
    let spacer_occ = spacer_reply["occurrence"].as_u64().expect("Spacer occurrence ID");
    host.execute(
        "solid.box",
        json!({
            "length": 10.0, "width": 10.0, "height": 10.0,
            "corner": [0.0, -100.0, 0.0], "operation": "new", "body_name": "SpacerBody"
        }),
    )
    .expect("Spacer box");

    // 2. Create grounded "Base" (40 x 40 x 20 mm, corner at origin -> centroid [0.02, 0.02, 0.01] m).
    host.execute("component.activate", json!({ "component": "root" })).expect("activate root");
    let base_reply =
        host.execute("component.create", json!({ "name": "Base", "grounded": true })).expect("create Base");
    let base_occ = base_reply["occurrence"].as_u64().expect("Base occurrence ID");
    host.execute(
        "solid.box",
        json!({
            "length": 40.0, "width": 40.0, "height": 20.0,
            "corner": [0.0, 0.0, 0.0], "operation": "new", "body_name": "BaseBody"
        }),
    )
    .expect("Base box");

    // 3. Create movable "Arm" (100 x 20 x 20 mm, corner at origin) and move by [200, 50, 30] mm.
    host.execute("component.activate", json!({ "component": "root" })).expect("activate root");
    let arm_reply =
        host.execute("component.create", json!({ "name": "Arm", "grounded": false })).expect("create Arm");
    let arm_occ = arm_reply["occurrence"].as_u64().expect("Arm occurrence ID");
    host.execute(
        "solid.box",
        json!({
            "length": 100.0, "width": 20.0, "height": 20.0,
            "corner": [0.0, 0.0, 0.0], "operation": "new", "body_name": "ArmBody"
        }),
    )
    .expect("Arm box");
    host.execute("component.activate", json!({ "component": "root" })).expect("activate root");
    host.execute(
        "occurrence.move",
        json!({ "occurrence": arm_occ, "translate": [200.0, 50.0, 30.0], "capture": true }),
    )
    .expect("move Arm occurrence");

    // Verify bodies_si() returns world-placed centroid and vertices for Arm, NOT unplaced [0.05, 0.01, 0.01] m.
    let bodies_placed = host.bodies_si();
    assert_eq!(bodies_placed.len(), 3, "expected 3 placed component bodies, got {}", bodies_placed.len());
    let arm_body = bodies_placed
        .iter()
        .find(|b| b.occurrence_id == arm_occ)
        .unwrap_or_else(|| panic!("missing Arm body for occurrence_id={arm_occ} in {bodies_placed:?}"));

    let arm_centroid_expected = [0.25, 0.06, 0.04];
    let arm_vol_expected = 0.10 * 0.02 * 0.02;
    crate::common::measure("placed_arm_volume_m3", arm_body.volume_m3, arm_vol_expected);
    // exact box kernel: observed 0 (relative round-off 1e-16)
    assert_rel_close(arm_body.volume_m3, arm_vol_expected, 1e-9, "placed Arm volume");
    assert!(
        vec_dist(arm_body.centroid_m, arm_centroid_expected) < 1e-4,
        "placed Arm centroid {:?} vs expected {:?} (unplaced origin would be [0.05, 0.01, 0.01])",
        arm_body.centroid_m,
        arm_centroid_expected
    );
    assert!(!arm_body.verts_m.is_empty(), "Arm mesh vertices must not be empty");
    for &v in &arm_body.verts_m {
        assert!(
            v[0] >= 0.20 - 1e-4 && v[0] <= 0.30 + 1e-4
                && v[1] >= 0.05 - 1e-4 && v[1] <= 0.07 + 1e-4
                && v[2] >= 0.03 - 1e-4 && v[2] <= 0.05 + 1e-4,
            "placed Arm vertex {v:?} lies outside world bbox [0.20..0.30, 0.05..0.07, 0.03..0.05]"
        );
    }

    // 4. Create a revolute joint on non-Z axis (+X) at offset origin [40, 20, 10] mm between Base and Arm.
    host.execute(
        "joint.create",
        json!({
            "type": "revolute",
            "name": "HingeX",
            "flip": true,
            "a": { "occurrence": "Base", "point": [40.0, 20.0, 10.0], "z": [1.0, 0.0, 0.0] },
            "b": { "occurrence": "Arm", "point": [200.0, 60.0, 40.0], "z": [1.0, 0.0, 0.0] },
            "quiet": true
        }),
    )
    .expect("joint.create HingeX");

    let joints = host.joints_si();
    assert_eq!(joints.len(), 1, "expected 1 SolidCraft joint, got {}", joints.len());
    let sc_j = &joints[0];
    let expected_origin = [0.04, 0.02, 0.01];
    let expected_axis = [1.0, 0.0, 0.0];
    assert_eq!(sc_j.name, "HingeX");
    assert_eq!(sc_j.occ_a, base_occ, "joint occ_a must match Base occurrence");
    assert_eq!(sc_j.occ_b, arm_occ, "joint occ_b must match Arm occurrence");
    assert!(
        vec_dist(sc_j.origin_m, expected_origin) < 1e-4,
        "joints_si origin {:?} vs expected {:?}",
        sc_j.origin_m,
        expected_origin
    );
    assert!(
        vec_dot(sc_j.axis, expected_axis).abs() > 0.999,
        "joints_si axis {:?} must align with +X {:?} (not hardcoded +Z)",
        sc_j.axis,
        expected_axis
    );

    // 5. Verify host_to_assembly_asset attaches the joint to exact Base and Arm instances (never Spacer).
    let bodies_after = host.bodies_si();
    let asm = host_to_assembly_asset(&mut host, "PlacedAsm", Some("steel_s355"));
    assert_eq!(asm.instances.len(), bodies_after.len());
    assert_eq!(asm.joints.len(), 1, "expected 1 migrated AssemblyJoint");

    let inst_for_occ = |target_occ: u64| -> String {
        let idx = bodies_after
            .iter()
            .position(|b| b.occurrence_id == target_occ)
            .unwrap_or_else(|| panic!("no body for occurrence {target_occ}"));
        asm.instances[idx].id.clone()
    };
    let spacer_inst_id = inst_for_occ(spacer_occ);
    let base_inst_id = inst_for_occ(base_occ);
    let arm_inst_id = inst_for_occ(arm_occ);

    let aj = &asm.joints[0];
    assert_eq!(aj.kind, JointKind::Revolute);
    assert_eq!(
        aj.part_a.as_deref(),
        Some(base_inst_id.as_str()),
        "joint part_a ({:?}) must attach to Base ({base_inst_id}), not Spacer ({spacer_inst_id})",
        aj.part_a
    );
    assert_eq!(
        aj.part_b, arm_inst_id,
        "joint part_b ({}) must attach to Arm ({arm_inst_id}), not Spacer ({spacer_inst_id})",
        aj.part_b
    );
    assert!(
        vec_dist(aj.frame_origin, expected_origin) < 1e-4,
        "AssemblyJoint frame_origin {:?} vs expected {:?}",
        aj.frame_origin,
        expected_origin
    );
    assert!(
        vec_dot(aj.axis, expected_axis).abs() > 0.999,
        "AssemblyJoint axis {:?} must align with +X",
        aj.axis
    );
}

#[test]
fn format4_to_format5_migration_promotes_cad_document_and_is_idempotent() {
    // Generate a real SolidCraft design JSON (80 x 50 x 20 mm box, V = 8.0e-5 m^3) to embed in a v4 fixture.
    let mut host = SolidCraftHost::new("V4Bracket");
    host.add_box_si(0.08, 0.05, 0.02, [0.0, 0.0, 0.0], "new").expect("v4 box");
    let sc_json = host.to_design_json().expect("v4 solidcraft_json");

    // Frozen Format 4 project JSON: no `cad_documents`, no `cad_source`, no `persistent_face_names`.
    let v4_value = json!({
        "name": "Format 4 SolidCraft Assembly Fixture",
        "description": "Format 4 project containing an AssemblyAsset with embedded solidcraft_json and a legacy GeomOp::Box asset.",
        "components": [],
        "connections": [],
        "study": {
            "kind": "Transient",
            "t_end": 1.0,
            "dt": 0.01,
            "out_dt": 0.05,
            "integrator": "EulerImplicitLinearized",
            "max_iters": 10,
            "tol": 0.0,
            "gravity": [0.0, 0.0, -9.81],
            "n_modes": 4,
            "damped_modal": false,
            "modal_preload": false,
            "static_nonlinear": true
        },
        "format": 4,
        "next_id": 1,
        "next_geom_id": 3,
        "physics_flags": { "baseline_version": "0.6.0" },
        "geometries": [
            {
                "id": 1,
                "name": "Frame",
                "dim": "D3",
                "features": [
                    {
                        "id": 1,
                        "name": "FrameBox",
                        "enabled": true,
                        "op": "Union",
                        "shape": {
                            "type": "Box",
                            "center": [0.0, 0.0, 0.0],
                            "size": [0.08, 0.05, 0.02],
                            "rot_deg": [0.0, 0.0, 0.0]
                        }
                    }
                ],
                "cad_link": {
                    "assembly_id": "V4BracketAsm",
                    "instance_id": "frame_inst",
                    "sync_mesh": true,
                    "sync_mass": true,
                    "sync_frames": true
                }
            },
            {
                "id": 2,
                "name": "LegacyFloorBox",
                "dim": "D3",
                "features": [
                    {
                        "id": 1,
                        "name": "Floor",
                        "enabled": true,
                        "op": "Union",
                        "shape": {
                            "type": "Box",
                            "center": [0.0, 0.0, -0.05],
                            "size": [0.20, 0.10, 0.05],
                            "rot_deg": [0.0, 0.0, 0.0]
                        }
                    }
                ]
            }
        ],
        "assemblies": [
            {
                "name": "V4BracketAsm",
                "parts": [],
                "instances": [
                    {
                        "id": "frame_inst",
                        "name": "Frame",
                        "part_id": "frame_part",
                        "transform": { "pos": [0.0, 0.0, 0.0], "quat": [1.0, 0.0, 0.0, 0.0] },
                        "fixed": true,
                        "material_override": "steel_s355",
                        "physics_role": "FeSolid"
                    },
                    {
                        "id": "arm_inst",
                        "name": "Arm",
                        "part_id": "arm_part",
                        "transform": { "pos": [0.10, 0.0, 0.0], "quat": [1.0, 0.0, 0.0, 0.0] },
                        "fixed": false,
                        "material_override": "al_6061_t6",
                        "physics_role": "RigidBody"
                    }
                ],
                "joints": [
                    {
                        "id": "sc_joint_7",
                        "name": "DrivePivot",
                        "kind": "Revolute",
                        "part_a": "frame_inst",
                        "part_b": "arm_inst",
                        "frame_origin": [0.04, 0.0, 0.0],
                        "axis": [0.0, 0.0, 1.0],
                        "axis_b": null,
                        "limits": null,
                        "motor": { "kind": "Rotational", "mode": "Speed", "value": 2.5 },
                        "offset_param": null,
                        "source_mate": "solidcraft:revolute"
                    }
                ],
                "exposed_params": [],
                "solidcraft_json": sc_json
            }
        ]
    });
    let v4_json_str = serde_json::to_string(&v4_value).expect("serialize v4 fixture");
    let mut p: Project = serde_json::from_str(&v4_json_str).expect("deserialize Format 4 project fixture");
    assert_eq!(p.format, 4);
    assert!(p.cad_documents.is_empty());

    // 1. Run Format 4 -> 5 migration.
    let log1 = migrate(&mut p);
    assert_eq!(FORMAT, 5, "expected current model FORMAT == 5");
    assert_eq!(p.format, 5, "migrated project must have format == 5");
    assert!(!log1.is_empty(), "migration log should record CadDocument promotion");

    assert_eq!(p.cad_documents.len(), 1, "expected 1 promoted CadDocument");
    let doc = &p.cad_documents[0];
    assert_eq!(doc.id, "cad_1");
    assert_eq!(doc.name, "V4BracketAsm");
    assert_eq!(doc.default_material_id.as_deref(), Some("steel_s355"));

    // Verify the migrated physics settings of the bodies, and the motor of joint 7.
    let frame = doc.body_physics.get("Frame").expect("physics of Frame");
    assert_eq!(frame.material_id.as_deref(), Some("steel_s355"));
    assert_eq!(frame.physics_role, Some(PhysicsRole::FeSolid));
    assert_eq!(frame.fixed, Some(true));

    let arm = doc.body_physics.get("Arm").expect("physics of Arm");
    assert_eq!(arm.material_id.as_deref(), Some("al_6061_t6"));
    assert!(doc.body_role("Arm", false) == PhysicsRole::RigidBody);
    assert_ne!(arm.fixed, Some(true));

    let motor = doc.joint_motors.get(&7).expect("motor of joint 7");
    assert_eq!((motor.mode.as_str(), motor.value), ("Speed", 2.5));

    // Verify promoted SolidCraft document reloads with exact volume 8.0e-5 m^3.
    let mut reloaded = SolidCraftHost::from_design_json(&doc.design_json).expect("reload migrated CadDocument");
    let bodies = reloaded.bodies_si();
    assert_eq!(bodies.len(), 1);
    crate::common::measure("migrated_cad_document_volume_m3", bodies[0].volume_m3, 0.08 * 0.05 * 0.02);
    assert_rel_close(bodies[0].volume_m3, 0.08 * 0.05 * 0.02, 1e-9, "migrated CadDocument volume");

    // Verify matching GeometryAsset #1 linked via cad_source, while legacy GeomOp::Box #2 stays untouched.
    let linked_geom = p.geometries.iter().find(|g| g.id == 1).expect("Frame GeometryAsset");
    assert_eq!(
        linked_geom.cad_source,
        Some(CadSourceRef {
            doc_id: "cad_1".into(),
            target: CadSourceTarget::Body { name: "Frame".into(), occurrence_id: 0 },
        })
    );

    let legacy_geom = p.geometries.iter().find(|g| g.id == 2).expect("LegacyFloorBox GeometryAsset");
    assert!(legacy_geom.cad_source.is_none(), "legacy GeomOp::Box must not gain a cad_source");
    assert_eq!(legacy_geom.features.len(), 1);
    assert!(matches!(legacy_geom.features[0].shape, GeomOp::Box { .. }), "legacy GeomOp::Box must stay untouched");

    // 2. Verify second migrate() call is strictly idempotent.
    let snapshot_after_first = serde_json::to_string(&p).expect("serialize post-migration project");
    let log2 = migrate(&mut p);
    assert!(log2.is_empty(), "second migrate() must be a no-op, got {log2:?}");
    assert_eq!(p.cad_documents.len(), 1, "second migrate() must not duplicate CadDocument");
    let snapshot_after_second = serde_json::to_string(&p).expect("serialize post-idempotent project");
    assert_eq!(snapshot_after_second, snapshot_after_first, "second migrate() mutated project state");
}

#[test]
fn persistent_facename_selector_resolves_and_blocks_on_lost_face() {
    // 1. Author a 100 x 60 x 40 mm box centered at origin -> top face at z = +0.02 m, area = 0.006 m^2.
    let mut host = SolidCraftHost::new("FaceNameBox");
    host.execute(
        "solid.box",
        json!({
            "length": 100.0, "width": 60.0, "height": 40.0,
            "center": [0.0, 0.0, 0.0], "operation": "new", "body_name": "Block"
        }),
    )
    .expect("solid.box");
    let bodies = host.bodies_si();
    assert_eq!(bodies.len(), 1);
    let body = &bodies[0];
    assert!(
        body.face_names.len() >= 6 && body.face_names.iter().any(|s| !s.is_empty()),
        "SolidCraft box must populate persistent face_names, got {:?}",
        body.face_names
    );

    let mut p = Project::default();
    let doc_id = p.add_cad_document(CadDocument {
        id: String::new(),
        name: "FaceNameBox".into(),
        design_json: host.to_design_json().expect("design_json"),
        default_material_id: Some("steel_s355".into()),
        ..Default::default()
    });
    let synced_ids = sync_cad_document_bodies(&mut p, &doc_id, &bodies);
    assert_eq!(synced_ids.len(), 1);
    let aid = synced_ids[0];

    // Attach a rigid body component so validate(&p) checks a non-empty model.
    let cid = p.add("body", [120.0, 120.0]);
    p.rename(cid, "BlockBody");
    if let Some(c) = p.comp_mut(cid) {
        c.geom = Some(GeomRef { asset_id: aid, region: None, profile: None, interfaces: Vec::new() });
    }

    // Discover the exact persistent face name of the top (+Z, z = +0.02 m) face from preview.
    let env = empty_env();
    let preview0 = eval_preview(&p.geometries[0], &env, Some(&p.geometries)).expect("eval_preview");
    assert_eq!(preview0.face_names, body.face_names, "preview must carry persistent_face_names");

    let top_fid = preview0
        .tris
        .iter()
        .zip(&preview0.face_ids)
        .find_map(|(t, &fid)| {
            t.iter().all(|&vi| (preview0.verts[vi as usize][2] - 0.02).abs() < 1e-4).then_some(fid)
        })
        .expect("top face at z = +0.02 m in preview");
    let top_face_name = preview0.face_names.get(top_fid as usize).cloned().expect("top face persistent name");
    assert!(!top_face_name.is_empty(), "top face persistent name must be non-empty");
    let top_hint = [0.0, 0.0, 0.02];

    // Configure FaceName interface and a fast Tet4 mesh spec.
    p.geometries[0].interfaces = vec![GeomInterfaceDef {
        name: "top_load".into(),
        entity_kind: GeomEntityKind::Face,
        selectors: vec![GeomSelector::FaceName {
            name: top_face_name.clone(),
            body: Some(body.name.clone()),
            hint_point: Some(top_hint),
        }],
        surface_only: true,
        frame_axis: None,
        default_domain: Some(Domain::Mech),
    }];
    p.geometries[0].mesh_spec = Some(MeshSpec {
        size: 0.025,
        min_size: 0.015,
        ..MeshSpec::default_for(GeomDim::D3)
    });
    sync_geometries(&mut p);

    // 2. Verify valid FaceName resolves exact top-face nodes/facets and validates with ZERO errors.
    let mesh = mesh_asset(&p.geometries[0], &env).expect("mesh SolidCraft box");
    let resolved = resolve_interfaces(&mesh, &p.geometries[0], Some(&preview0)).expect("resolve_interfaces");
    let top_res = resolved.iter().find(|r| r.name == "top_load").expect("top_load resolved interface");
    assert!(!top_res.nodes.is_empty(), "FaceName must select top-face nodes");
    assert!(!top_res.facets.is_empty(), "FaceName must select top-face facets");
    let rb_facets = mesh.region_boundary_facets();
    let area: f64 = top_res.facets.iter().map(|&fi| facet_area(&mesh, &rb_facets[fi])).sum();
    let area_exact = 0.10 * 0.06; // 0.006 m^2
    // Isosurface-stuffed Tet4 meshes on triangulated SurfaceImport boxes place interior top-face
    // nodes exactly on z = +0.02 m, while perimeter rim tets bevel sharp 90° edges by O(h/2).
    let mean_edge = mesh.mean_edge().max(1e-4);
    let exact_cnt = top_res.nodes.iter().filter(|&&nid| (mesh.nodes[nid as usize][2] - 0.02).abs() < 1e-6).count();
    assert!(
        exact_cnt * 100 >= top_res.nodes.len() * 95,
        "at least 95% of FaceName top-face nodes must lie exactly on z = +0.02 m ({exact_cnt}/{})",
        top_res.nodes.len()
    );
    for &nid in &top_res.nodes {
        let z = mesh.nodes[nid as usize][2];
        assert!(
            z <= 0.02 + 1e-5 && z >= 0.02 - mean_edge,
            "selected node #{nid} z = {z:.6} m outside top-face bevel band [+{:.6}, +0.02001]",
            0.02 - mean_edge
        );
    }
    crate::common::measure("facename_top_face_area_m2", area, area_exact);
    crate::common::measure("facename_top_face_exact_node_fraction", exact_cnt as f64 / top_res.nodes.len() as f64, 1.0);
    // the top face is the exact 0.10 x 0.06 rectangle: observed 1.4e-16 relative
    assert_rel_close(area, area_exact, 1e-9, "FaceName resolved top-face area");

    assert!(
        check_unresolved_interfaces(&p.geometries[0], &preview0).is_empty(),
        "valid FaceName must have zero unresolved interfaces"
    );
    let errs_valid = validation_errors(&p);
    assert!(errs_valid.is_empty(), "valid FaceName project must have zero validation errors: {errs_valid:?}");

    // 3. Simulate a topology edit removing `top_face_name` from persistent_face_names:
    //    strict exact matching must return 0 nodes/facets, report advisory hint, and block validation.
    let replacement_name = "F999:renamed_top_face".to_string();
    p.geometries[0].persistent_face_names[top_fid as usize] = replacement_name.clone();
    let mut preview_lost = preview0.clone();
    preview_lost.face_names = p.geometries[0].persistent_face_names.clone();

    let resolved_lost =
        resolve_interfaces(&mesh, &p.geometries[0], Some(&preview_lost)).expect("resolve_interfaces after loss");
    let top_lost = resolved_lost.iter().find(|r| r.name == "top_load").expect("top_load entry after loss");
    assert!(
        top_lost.facets.is_empty() && top_lost.nodes.is_empty(),
        "lost FaceName must resolve to 0 facets and 0 nodes (no silent fallback), got {} facets / {} nodes",
        top_lost.facets.len(),
        top_lost.nodes.len()
    );

    let unresolved = check_unresolved_interfaces(&p.geometries[0], &preview_lost);
    assert_eq!(unresolved.len(), 1, "expected 1 unresolved FaceName diagnostic, got {unresolved:?}");
    assert_eq!(unresolved[0].interface_name, "top_load");
    assert_eq!(unresolved[0].missing_face_name, top_face_name);
    assert_eq!(
        unresolved[0].suggested_face_id,
        Some(top_fid),
        "advisory candidate near hint_point should point to top face #{top_fid}"
    );
    assert_eq!(
        unresolved[0].suggested_face_name.as_deref(),
        Some(replacement_name.as_str()),
        "advisory candidate should carry nearest face's persistent name"
    );

    let issues = validate(&p);
    let blocking: Vec<_> = issues
        .iter()
        .filter(|iss| iss.error && iss.msg.contains("top_load") && iss.msg.contains(&top_face_name))
        .collect();
    assert!(
        !blocking.is_empty(),
        "validate(&p) must emit a blocking error == true issue for missing FaceName '{top_face_name}'; got {issues:?}"
    );
}

#[test]
fn geom_asset_conversion_and_autolinked_cad_document_param_sweep() {
    // 1. Convert a parametric 3D GeomOp::Box (`size = [L, 0.05, 0.04] m`, L_0 = 0.20 m) via geom_asset_to_cad_document.
    let (l0, l1, w, h, rho) = (0.20_f64, 0.50_f64, 0.05_f64, 0.04_f64, 7850.0_f64);
    let box_asset = GeometryAsset {
        id: 1,
        name: "ParamBeam".into(),
        dim: GeomDim::D3,
        plane: Plane::default(),
        features: vec![GeomFeature {
            id: 1,
            name: "BeamBox".into(),
            enabled: true,
            op: BoolOpOrMod::Union,
            region: None,
            shape: GeomOp::Box {
                center: v3_num([0.0, 0.0, 0.0]),
                size: [ParamNum::expr("L"), ParamNum::num(w), ParamNum::num(h)],
                rot_deg: v3_num([0.0; 3]),
            },
        }],
        ..Default::default()
    };
    let mut doc = geom_asset_to_cad_document(&box_asset, &BTreeMap::from([("L".into(), (l0, "m".into()))]))
        .expect("geom_asset_to_cad_document 3D box");

    // Also verify 2D parametric sketch conversion and unsupported-op rejection.
    let sketch_asset = GeometryAsset {
        id: 2,
        name: "FlangeProfile".into(),
        dim: GeomDim::D2,
        plane: Plane::default(),
        features: vec![
            GeomFeature {
                id: 1,
                name: "OuterRect".into(),
                enabled: true,
                op: BoolOpOrMod::Union,
                region: None,
                shape: GeomOp::Rect {
                    center: v2_num([0.0, 0.0]),
                    size: [ParamNum::expr("W_sk"), ParamNum::num(0.03)],
                    angle_deg: ParamNum::num(0.0),
                },
            },
            GeomFeature {
                id: 2,
                name: "CenterHole".into(),
                enabled: true,
                op: BoolOpOrMod::Subtract,
                region: None,
                shape: GeomOp::Circle { center: v2_num([0.0, 0.0]), radius: ParamNum::num(0.008) },
            },
        ],
        ..Default::default()
    };
    let sk_doc = geom_asset_to_cad_document(&sketch_asset, &BTreeMap::from([("W_sk".into(), (0.08, "m".into()))]))
        .expect("geom_asset_to_cad_document 2D sketch");
    let sk_host = SolidCraftHost::from_design_json(&sk_doc.design_json).expect("reload 2D sketch CadDocument");
    let w_sk_param = sk_host.parameters().into_iter().find(|p| p.name == "W_sk").expect("W_sk registered in 2D doc");
    assert_rel_close(w_sk_param.value_si, 0.08, 1e-6, "converted 2D sketch W_sk in SI metres");

    let unsupported_asset = GeometryAsset {
        id: 3,
        name: "EllipsoidOnly".into(),
        dim: GeomDim::D3,
        features: vec![GeomFeature {
            id: 1,
            name: "Ellip".into(),
            enabled: true,
            op: BoolOpOrMod::Union,
            region: None,
            shape: GeomOp::Ellipsoid { center: v3_num([0.0; 3]), semi: v3_num([0.05, 0.03, 0.02]) },
        }],
        ..Default::default()
    };
    assert!(
        geom_asset_to_cad_document(&unsupported_asset, &BTreeMap::new()).is_err(),
        "unsupported GeomOp::Ellipsoid must return a clear Err"
    );

    // 2. A dimension named automatically (`d1`, made by the model) is hidden from collect_cad_document_params; a
    //    parameter that the user called `d999` is not.
    let mut host = SolidCraftHost::from_design_json(&doc.design_json).expect("reload converted 3D CadDocument");
    let _ = host.add_parameter("d1", "15 mm", "mm", "Auto dim"); // the design may already have one
    host.add_parameter("d999", "25 mm", "mm", "Named by the user").expect("add d999");
    let mut design: serde_json::Value =
        serde_json::from_str(&host.to_design_json().expect("updated design_json")).expect("design JSON");
    let params = design["params"].as_array_mut().expect("design params");
    for p in params.iter_mut().filter(|p| p["name"] == "d1") {
        p["model"] = serde_json::Value::Bool(true);
    }
    doc.design_json = design.to_string();
    doc.default_material_id = Some("steel_s355".into());

    let bodies0 = host.bodies_si();
    assert_eq!(bodies0.len(), 1);
    let v0_exact = l0 * w * h; // 4.0e-4 m^3
    let v1_exact = l1 * w * h; // 1.0e-3 m^3
    crate::common::measure("converted_box_volume_m3", bodies0[0].volume_m3, v0_exact);
    assert_rel_close(bodies0[0].volume_m3, v0_exact, 1e-9, "initial converted box volume");

    // 3. Attach CadDocument to Project, sync bodies, and check auto-linked parameter collection.
    let mut p = Project::default();
    let doc_id = p.add_cad_document(doc);
    let synced_ids = sync_cad_document_bodies(&mut p, &doc_id, &bodies0);
    assert_eq!(synced_ids.len(), 1);
    let aid = synced_ids[0];

    let cad_params = collect_cad_document_params(&p);
    let l_entry = cad_params
        .iter()
        .find(|(name, _, _, did)| name == "L" && did == &doc_id)
        .unwrap_or_else(|| panic!("expected 'L' in collect_cad_document_params, got {cad_params:?}"));
    assert_rel_close(l_entry.1, l0, 1e-9, "collected CAD param L in SI metres");
    assert_eq!(l_entry.2, "m");
    assert!(
        !cad_params.iter().any(|(name, ..)| name == "d1"),
        "automatic dimension names (model-made `^d[0-9]+$`) must be excluded from collect_cad_document_params, got {cad_params:?}"
    );
    assert!(
        cad_params.iter().any(|(name, ..)| name == "d999"),
        "a parameter the user named `d999` must stay in collect_cad_document_params, got {cad_params:?}"
    );

    // Auto-linked case environment must include "L" even before adding it to CaseSetup.
    let auto_env = case_env_with_cad_params(&p, 0);
    let &(env_l, ref env_u) = auto_env.get("L").expect("case_env_with_cad_params must auto-inject 'L'");
    assert_rel_close(env_l, l0, 1e-9, "auto-injected env L");
    assert_eq!(env_u, "m");

    // 4. Bind a rigid body and sweep L = [0.20, 0.50] m via sync_cad_documents_for_case.
    let body_id = p.add("body", [120.0, 120.0]);
    p.rename(body_id, "BeamBody");
    if let Some(c) = p.comp_mut(body_id) {
        c.geom = Some(GeomRef { asset_id: aid, region: None, profile: None, interfaces: Vec::new() });
        c.params.insert("density".into(), Value::Num(rho));
    }
    sync_geometries(&mut p);

    p.cases.cases = vec![
        Case { name: "L=0.20m".into(), active: true },
        Case { name: "L=0.50m".into(), active: true },
    ];
    p.cases.params.push(CaseParam {
        name: "L".into(),
        unit: "m".into(),
        description: "Beam length".into(),
        values: vec![l0, l1],
    });

    let mut p0 = p.clone();
    let mut p1 = p.clone();
    let rep0 = sync_cad_documents_for_case(&mut p0, 0).expect("sync_cad_documents_for_case case 0");
    let rep1 = sync_cad_documents_for_case(&mut p1, 1).expect("sync_cad_documents_for_case case 1");
    assert!(rep0.assemblies_synced >= 1 && rep0.geometries_updated >= 1 && rep0.components_updated >= 1);
    assert!(rep1.assemblies_synced >= 1 && rep1.geometries_updated >= 1 && rep1.components_updated >= 1);

    let prev0 = eval_preview(&p0.geometries[0], &empty_env(), None).expect("eval_preview case 0");
    let prev1 = eval_preview(&p1.geometries[0], &empty_env(), None).expect("eval_preview case 1");
    assert_rel_close(prev0.props.volume, v0_exact, 1e-3, "Case 0 synced GeometryAsset volume");
    assert_rel_close(prev1.props.volume, v1_exact, 1e-3, "Case 1 synced GeometryAsset volume");
    assert_rel_close(prev1.props.volume / prev0.props.volume, l1 / l0, 1e-3, "synced GeometryAsset volume ratio");

    let read_mass = |proj: &Project| -> f64 {
        match proj.comp(body_id).and_then(|c| c.params.get("mass")) {
            Some(Value::Num(m)) => *m,
            other => panic!("unexpected synced body mass: {other:?}"),
        }
    };
    assert_rel_close(read_mass(&p0), rho * v0_exact, 1e-3, "Case 0 synced steel body mass");
    assert_rel_close(read_mass(&p1), rho * v1_exact, 1e-3, "Case 1 synced steel body mass");
}
