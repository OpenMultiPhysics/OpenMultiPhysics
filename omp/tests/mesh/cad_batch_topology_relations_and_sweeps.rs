//! Parametric CAD batch execution, semantic topology queries, assembly relation detection,
//! `CadLink` surgical per-case sweeps, cached external script fallback, and industrial kit
//! physics/port-mating validation tests.
//!
//! Analytic references (SI units):
//! 1. **SolidCraft transactional batch (`vars`, arithmetic, `repeat`, `$select`, rollback):**
//!    A `100 x 60 x 20 mm` plate (`V_plate0 = 1.2e-4 m^3`) with two `R = 5 mm` through-holes
//!    at `x = +-30 mm` (`V_holes = 2 * pi * (0.005)^2 * 0.02 = 3.14159265e-6 m^3`) and a
//!    coaxial `R = 8 mm`, `H = 15 mm` cylindrical boss seated on `$select(top_face)` at
//!    `z = +10 mm` (`V_boss = pi * (0.008)^2 * 0.015 = 3.01592895e-6 m^3`) has exact total
//!    volume `V_total = 1.19874336e-4 m^3` and bounding box `[0.10, 0.06, 0.035] m`.
//! 2. **Assembly relation detection (`detect_assembly_relations`):**
//!    - Two touching `0.10 x 0.10 x 0.04 m` plates meet flush at `z = 0.02 m` (`BondedContact`,
//!      overlap area `0.01 m^2`, gap `0 m`).
//!    - A `0.08 x 0.008 x 0.05 m` web (aspect ratio `10 >= 4`, width `8 mm <= 25 mm`) meets
//!      the upper plate at `z = 0.06 m` (`WeldSeam`, seam length `0.08 m`, gap `0 m`).
//!    - A `R = 10.0 mm`, `H = 40 mm` pin inside a coaxial `D = 20.2 mm`, `H = 40 mm` bore
//!      has radial clearance `1e-4 m` and matched axial length (`RevoluteJoint`); extending the
//!      pin to `H = 90 mm` with no axial stop yields `CylindricalJoint`.
//! 3. **Surgical `CadLink` case sweep:**
//!    A steel S355 (`rho = 7850 kg/m^3`) bar of cross-section `0.05 x 0.04 m` and length
//!    `L_0 = 0.20 m` vs `L_1 = 0.40 m` has exact masses `m_0 = 3.14 kg`, `m_1 = 6.28 kg`,
//!    principal centroidal inertias `I_xx = m*(W^2+H^2)/12`, `I_yy = m*(L^2+H^2)/12`,
//!    `I_zz = m*(L^2+W^2)/12`, and static fixed-joint vertical reaction under `g = 9.81 m/s^2`
//!    plus external downward force `F_ext = 50 N` equal to `F_k = m_k * g + F_ext`.
//! 4. **External script fallback:**
//!    With opt-in script execution disabled (`cad_scripts_allowed() == false`), a cached STEP
//!    payload (`0.06 x 0.04 x 0.02 m`, `V = 4.8e-5 m^3`) evaluates directly without spawning
//!    the referenced script file.
//! 5. **Parametric industrial kit & rigid port mating:**
//!    All 27 catalog assemblies satisfy watertight closed-mesh topology, positive finite mass,
//!    symmetric positive-definite (SPD) inertia tensors (Sylvester's criterion), valid joint
//!    travel limits, and zero volumetric interference. Exact SE(3) port mating satisfies
//!    `||p_B' - p_A|| < 1e-9 m`, `n_A . n_B' <= -1 + 1e-9`, `u_A . u_B' >= 1 - 1e-9`.

use crate::common::{assert_rel_close, last, validation_errors};
use omp::geom::asset_kit::{KIT_CATALOG, build_kit_asset, connect_assembly_ports};
use omp::geom::cad_bridge::{ConvertOptions, convert_assembly_to_project, sync_assemblies_for_case};
use omp::geom::eval::{empty_env, eval_asset, resolve_external_script_source};
use omp::geom::solidcraft_bridge::{
    host_to_assembly_asset, measure_solidcraft_assembly, query_solidcraft_topology,
    run_solidcraft_batch_on_assembly, topology_solidcraft_assembly,
};
use omp::geom::{
    ExternalCadFormat, ExternalScriptSource, GeomDim, GeometryAsset, cad_scripts_allowed,
    set_allow_cad_scripts,
};
use omp::materials::find_builtin_material;
use omp::model::{Case, FnSpec, Integrator, StudyKind, Value, base64_encode};
use omp::run::run_case;
use omp_cad::mates::{RelationKind, detect_assembly_relations};
use omp_cad::{
    AssemblyAsset, AssemblyJoint, CadFeatureKind, CadPart, DimValue, FeatureOp, JointKind,
    PartInstance, PhysicsRole, SizePreset, Transform3D, compute_mass_props, evaluate_part,
    heal_mesh, material_density_kg_m3, verify_asset_physics_report,
};
use serde_json::json;
use solidcraft_embed::SolidCraftHost;
use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::sync::atomic::AtomicBool;

fn vec_norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn vec_dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    vec_norm([a[0] - b[0], a[1] - b[1], a[2] - b[2]])
}

fn vec_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn is_inertia_spd(i: [[f64; 3]; 3]) -> bool {
    let m1 = i[0][0];
    let m2 = i[0][0] * i[1][1] - i[0][1] * i[1][0];
    let det = i[0][0] * (i[1][1] * i[2][2] - i[1][2] * i[2][1])
        - i[0][1] * (i[1][0] * i[2][2] - i[1][2] * i[2][0])
        + i[0][2] * (i[1][0] * i[2][1] - i[1][1] * i[2][0]);
    m1.is_finite() && m2.is_finite() && det.is_finite() && m1 > 0.0 && m2 > 0.0 && det > 0.0
}

#[test]
fn solidcraft_batch_vars_repeat_select_and_rollback() {
    // 1. Seed a SolidCraft plate (100 x 60 x 20 mm) and convert to AssemblyAsset with custom metadata.
    let mut host = SolidCraftHost::new("BatchPlate");
    host.execute(
        "solid.box",
        json!({
            "length": 100.0,
            "width": 60.0,
            "height": 20.0,
            "center": [0.0, 0.0, 0.0],
            "operation": "new",
            "body_name": "Plate"
        }),
    )
    .expect("initial solid.box");

    let mut asm = host_to_assembly_asset(&mut host, "BatchAsm", Some("steel_s355"));
    assert_eq!(asm.parts.len(), 1);
    assert_eq!(asm.instances.len(), 1);

    // Attach custom user metadata, custom joint, and a native non-ImportedMesh part to verify
    // non-destructive merging (`merge_host_into_assembly`) across batch execution.
    asm.instances[0].fixed = true;
    asm.instances[0].physics_role = PhysicsRole::FeSolid;
    asm.instances[0].material_override = Some("al_6061_t6".into());
    let plate_inst_id = asm.instances[0].id.clone();

    let mut native_sensor = CadPart::new("native_sensor_part", "NativeSensor");
    native_sensor.material_id = Some("al_6061_t6".into());
    native_sensor.add_feature(
        "SensorCube",
        CadFeatureKind::PrimitiveBox {
            center: [0.0, 0.0, 0.0],
            size: [
                DimValue::Value(0.01),
                DimValue::Value(0.01),
                DimValue::Value(0.01),
            ],
            op: FeatureOp::NewBody,
        },
    );
    asm.parts.push(native_sensor);
    asm.instances.push(PartInstance {
        id: "native_sensor".into(),
        name: "NativeSensor".into(),
        part_id: "native_sensor_part".into(),
        transform: Transform3D::from_translation([0.08, 0.0, 0.0]),
        fixed: true,
        material_override: None,
        physics_role: PhysicsRole::RigidBody,
    });
    asm.joints.push(AssemblyJoint {
        id: "custom_anchor".into(),
        name: "CustomAnchor".into(),
        kind: JointKind::Fixed,
        part_a: None,
        part_b: plate_inst_id.clone(),
        frame_origin: [0.0, 0.0, -0.01],
        axis: [0.0, 0.0, 1.0],
        axis_b: None,
        limits: None,
        motor: None,
        offset_param: None,
        source_mate: "user:custom_fixed".into(),
    });

    // 2. Run transactional batch with vars, arithmetic expressions, repeat loop, $select, and SI assertions.
    let v_plate_exact = 0.10 * 0.06 * 0.02 - 2.0 * PI * 0.005_f64.powi(2) * 0.02;
    let v_boss_exact = PI * 0.008_f64.powi(2) * 0.015;
    let v_total_exact = v_plate_exact + v_boss_exact;

    let batch = json!({
        "rollback_on_error": true,
        "vars": {
            "plate_h": 20.0,
            "hole_r": 5.0,
            "boss_r": 8.0,
            "boss_h": 15.0
        },
        "steps": [
            {
                "repeat": { "var": "i", "start": 0, "end": 2, "step": 1 },
                "steps": [
                    {
                        "cmd": "solid.cylinder",
                        "params": {
                            "radius": "{{ hole_r }}",
                            "height": "{{ plate_h + 10 }}",
                            "base": ["{{ -30 + i * 60 }}", 0.0, "{{ -plate_h / 2 - 5 }}"],
                            "operation": "cut"
                        }
                    }
                ]
            },
            {
                "cmd": "solid.cylinder",
                "params": {
                    "radius": "{{ boss_r }}",
                    "height": "{{ boss_h }}",
                    "base": "$select(top_face)",
                    "operation": "new",
                    "body_name": "Boss"
                }
            }
        ],
        "assertions": [
            { "kind": "body_count", "expected": 2 },
            {
                "kind": "volume_m3",
                "expected": "{{ (100*60*20 - 2*pi*hole_r*hole_r*20 + pi*boss_r*boss_r*boss_h) * 1e-9 }}",
                "rel_tol": 2e-3
            },
            { "kind": "bbox_size_m", "expected": [0.10, 0.06, 0.035], "abs_tol": 2e-4 }
        ]
    });

    let report = run_solidcraft_batch_on_assembly(&mut asm, &batch).expect("transactional batch");
    assert!(!report.rolled_back, "successful batch must not roll back");
    assert_eq!(report.steps_executed, 3, "expected 2 cut steps + 1 boss step");
    assert_eq!(report.assertions_passed, 3, "expected all 3 SI assertions to pass");
    assert_eq!(report.measure.body_count, 2);
    // Relative tolerance 2e-3 accounts for circular bore/cylinder tessellation chordal error.
    assert_rel_close(report.measure.total_volume_m3, v_total_exact, 2e-3, "batch total volume");

    // Verify non-destructive merge preserved custom instance settings, custom joint, and native part.
    let plate_inst = asm
        .instances
        .iter()
        .find(|i| i.id == plate_inst_id)
        .expect("Plate instance preserved");
    assert!(plate_inst.fixed, "non-destructive merge must preserve fixed flag");
    assert_eq!(
        plate_inst.physics_role,
        PhysicsRole::FeSolid,
        "non-destructive merge must preserve PhysicsRole"
    );
    assert_eq!(
        plate_inst.material_override.as_deref(),
        Some("al_6061_t6"),
        "non-destructive merge must preserve material_override"
    );
    assert!(
        asm.joints.iter().any(|j| j.id == "custom_anchor"),
        "non-destructive merge must preserve custom user joints"
    );
    assert!(
        asm.parts.iter().any(|p| p.id == "native_sensor_part")
            && asm.instances.iter().any(|i| i.id == "native_sensor"),
        "non-destructive merge must preserve native non-ImportedMesh parts and instances"
    );

    // 3. Verify measure_si, topology_summary_si, and query_topology_si via assembly bridge wrappers.
    let meas = measure_solidcraft_assembly(&asm).expect("measure_solidcraft_assembly");
    assert_eq!(meas.body_count, 2);
    assert_eq!(meas.closed_count, 2);
    assert_rel_close(meas.total_volume_m3, v_total_exact, 2e-3, "measure_si total volume");

    let topo = topology_solidcraft_assembly(&asm).expect("topology_solidcraft_assembly");
    assert_eq!(topo.len(), 2, "expected topology summary for Plate and Boss");
    let plate_topo = topo
        .iter()
        .find(|b| b.body == "Plate")
        .expect("Plate topology");
    let cyl_count = plate_topo
        .faces
        .iter()
        .filter(|f| f.surface_kind == "cylindrical")
        .count();
    assert!(
        cyl_count >= 2,
        "Plate with 2 holes must report >= 2 cylindrical faces, got {cyl_count}"
    );
    assert!(
        plate_topo.edges.len() >= 12,
        "Plate must report >= 12 feature edges, got {}",
        plate_topo.edges.len()
    );

    let q_holes = query_solidcraft_topology(
        &asm,
        &json!({ "kind": "cylindrical_faces", "body": "Plate", "r_min_m": 0.0045, "r_max_m": 0.0055 }),
    )
    .expect("query cylindrical_faces");
    assert_eq!(
        q_holes["count"].as_u64(),
        Some(2),
        "expected 2 cylindrical bore faces of R=5 mm, got {q_holes}"
    );

    let q_boss_top =
        query_solidcraft_topology(&asm, &json!({ "kind": "top_face", "body": "Boss" }))
            .expect("query Boss top_face");
    let boss_top_z = q_boss_top["centroid_m"][2]
        .as_f64()
        .expect("Boss top centroid z");
    assert!(
        (boss_top_z - 0.025).abs() < 1e-4,
        "Boss top face z = {boss_top_z:.6} m, expected 0.025 m (plate top 0.010 + boss height 0.015)"
    );

    // 4. Verify transactional rollback when a batch fails mid-way (both on AssemblyAsset and SolidCraftHost).
    let vol_before = meas.total_volume_m3;
    let failing_batch = json!({
        "rollback_on_error": true,
        "steps": [
            {
                "cmd": "solid.box",
                "params": {
                    "length": 300.0,
                    "width": 300.0,
                    "height": 300.0,
                    "center": [500.0, 0.0, 0.0],
                    "operation": "new",
                    "body_name": "TempJunk"
                }
            },
            {
                "cmd": "solid.nonexistent_command",
                "params": {}
            }
        ]
    });
    let err = run_solidcraft_batch_on_assembly(&mut asm, &failing_batch)
        .expect_err("mid-batch invalid command must fail and roll back");
    assert!(
        err.contains("rolled back"),
        "expected rollback message, got: {err}"
    );
    let meas_after = measure_solidcraft_assembly(&asm).expect("measure after rollback");
    assert_eq!(
        meas_after.body_count, 2,
        "rollback must leave body count unchanged at 2"
    );
    assert_rel_close(
        meas_after.total_volume_m3,
        vol_before,
        1e-9,
        "volume unchanged after assembly rollback",
    );

    // Also verify direct SolidCraftHost::execute_batch rollback on a failed SI assertion.
    let mut direct_host =
        SolidCraftHost::from_design_json(asm.solidcraft_json.as_deref().unwrap())
            .expect("reload host");
    let rev_before = direct_host.revision;
    let bad_assert_batch = json!({
        "rollback_on_error": true,
        "steps": [
            {
                "cmd": "solid.box",
                "params": {
                    "length": 50.0,
                    "width": 50.0,
                    "height": 50.0,
                    "center": [200.0, 0.0, 0.0],
                    "operation": "new",
                    "body_name": "ShouldRollBack"
                }
            }
        ],
        "assertions": [
            { "kind": "volume_m3", "expected": 999.0, "abs_tol": 1e-6 }
        ]
    });
    let assert_err = direct_host
        .execute_batch(&bad_assert_batch)
        .expect_err("failed SI assertion must roll back host");
    assert!(
        assert_err.contains("rolled back"),
        "expected rollback notice on failed assertion, got: {assert_err}"
    );
    assert_eq!(direct_host.revision, rev_before, "host revision must restore on rollback");
    let m_host = direct_host.measure_si();
    assert_eq!(m_host.body_count, 2, "direct host body count must remain 2 after rollback");
    assert_rel_close(
        m_host.total_volume_m3,
        vol_before,
        1e-9,
        "direct host volume unchanged after rollback",
    );
}

#[test]
fn assembly_relation_detection_bonded_weld_and_revolute() {
    // 1. Touching planar blocks:
    //    - plate_a (0.10 x 0.10 x 0.04 m, z in [-0.02, 0.02]) and
    //      plate_b (0.10 x 0.10 x 0.04 m, z in [0.02, 0.06]) -> BondedContact (area 0.01 m^2).
    //    - gusset  (0.08 x 0.008 x 0.05 m, z in [0.06, 0.11]) atop plate_b -> WeldSeam (L = 0.08 m).
    let mut plate_a = CadPart::new("plate_a_part", "PlateA");
    plate_a.add_feature(
        "BoxA",
        CadFeatureKind::PrimitiveBox {
            center: [0.0, 0.0, 0.0],
            size: [
                DimValue::Value(0.10),
                DimValue::Value(0.10),
                DimValue::Value(0.04),
            ],
            op: FeatureOp::NewBody,
        },
    );

    let mut plate_b = CadPart::new("plate_b_part", "PlateB");
    plate_b.add_feature(
        "BoxB",
        CadFeatureKind::PrimitiveBox {
            center: [0.0, 0.0, 0.04],
            size: [
                DimValue::Value(0.10),
                DimValue::Value(0.10),
                DimValue::Value(0.04),
            ],
            op: FeatureOp::NewBody,
        },
    );

    let mut gusset = CadPart::new("gusset_part", "Gusset");
    gusset.add_feature(
        "GussetWeb",
        CadFeatureKind::PrimitiveBox {
            center: [0.0, 0.0, 0.085],
            size: [
                DimValue::Value(0.08),
                DimValue::Value(0.008),
                DimValue::Value(0.05),
            ],
            op: FeatureOp::NewBody,
        },
    );

    // 2. Coaxial pin-in-bore pair separated in +X so it does not touch the planar stack:
    //    - housing: 0.08 x 0.08 x 0.04 m block centered at [0.30, 0, 0] with through-bore
    //      D = 0.0202 m (R_bore = 0.0101 m) along Z.
    //    - pin: R_pin = 0.0100 m, H = 0.04 m centered at [0.30, 0, 0] (matched length -> RevoluteJoint).
    let mut housing = CadPart::new("housing_part", "Housing");
    housing.add_feature(
        "HousingBlock",
        CadFeatureKind::PrimitiveBox {
            center: [0.30, 0.0, 0.0],
            size: [
                DimValue::Value(0.08),
                DimValue::Value(0.08),
                DimValue::Value(0.04),
            ],
            op: FeatureOp::NewBody,
        },
    );
    housing.add_feature(
        "Bore",
        CadFeatureKind::Hole {
            center: [0.30, 0.0, -0.02],
            axis: [0.0, 0.0, 1.0],
            diameter: DimValue::Value(0.0202),
            depth: DimValue::Value(0.04),
        },
    );

    let mut pin = CadPart::new("pin_part", "Pin");
    pin.add_feature(
        "PinShaft",
        CadFeatureKind::PrimitiveCylinder {
            center: [0.30, 0.0, 0.0],
            axis: [0.0, 0.0, 1.0],
            radius: DimValue::Value(0.0100),
            height: DimValue::Value(0.04),
            segments: 24,
            op: FeatureOp::NewBody,
        },
    );

    let make_inst = |id: &str, part_id: &str, fixed: bool| PartInstance {
        id: id.into(),
        name: id.into(),
        part_id: part_id.into(),
        transform: Transform3D::identity(),
        fixed,
        material_override: None,
        physics_role: PhysicsRole::RigidBody,
    };

    let mut asm = AssemblyAsset::new("RelationsAsm");
    asm.parts = vec![plate_a, plate_b, gusset, housing, pin];
    asm.instances = vec![
        make_inst("plate_a", "plate_a_part", true),
        make_inst("plate_b", "plate_b_part", false),
        make_inst("gusset", "gusset_part", false),
        make_inst("housing", "housing_part", true),
        make_inst("pin", "pin_part", false),
    ];

    let rels = detect_assembly_relations(&asm, 1e-3);
    let find_rel = |a: &str, b: &str, kind: RelationKind| {
        rels.iter().find(|r| {
            r.kind == kind
                && ((r.instance_a == a && r.instance_b == b)
                    || (r.instance_a == b && r.instance_b == a))
        })
    };

    // Bonded planar contact between plate_a and plate_b at z = 0.02 m, area = 0.01 m^2.
    let bonded = find_rel("plate_a", "plate_b", RelationKind::BondedContact)
        .unwrap_or_else(|| panic!("expected BondedContact between plate_a and plate_b; got {rels:?}"));
    assert_rel_close(bonded.contact_area_m2, 0.01, 1e-3, "bonded contact area");
    assert!(
        (bonded.origin_m[2] - 0.02).abs() < 1e-4,
        "bonded contact origin z = {:.6}, expected 0.02",
        bonded.origin_m[2]
    );
    assert!(
        bonded.axis[2].abs() > 0.99,
        "bonded contact normal should align with Z, got {:?}",
        bonded.axis
    );
    assert!(bonded.gap_m < 1e-4, "bonded gap = {:.2e} m", bonded.gap_m);

    // Narrow web-to-plate contact classified as WeldSeam at z = 0.06 m, seam length = 0.08 m.
    let weld = find_rel("plate_b", "gusset", RelationKind::WeldSeam)
        .unwrap_or_else(|| panic!("expected WeldSeam between plate_b and gusset; got {rels:?}"));
    assert_rel_close(weld.seam_length_m, 0.08, 1e-3, "weld seam length");
    assert!(
        (weld.origin_m[2] - 0.06).abs() < 1e-4,
        "weld seam origin z = {:.6}, expected 0.06",
        weld.origin_m[2]
    );
    assert!(weld.gap_m < 1e-4, "weld seam gap = {:.2e} m", weld.gap_m);

    // Coaxial pin-in-bore with matched axial span classified as RevoluteJoint at [0.30, 0, 0].
    let rev = find_rel("housing", "pin", RelationKind::RevoluteJoint)
        .unwrap_or_else(|| panic!("expected RevoluteJoint between housing and pin; got {rels:?}"));
    assert!(
        vec_dist(rev.origin_m, [0.30, 0.0, 0.0]) < 1e-3,
        "revolute origin {:?} vs expected [0.30, 0, 0]",
        rev.origin_m
    );
    assert!(
        rev.axis[2].abs() > 0.99,
        "revolute axis should align with Z, got {:?}",
        rev.axis
    );
    // 24-segment polygon approximation of bore/pin gives radial gap close to 1e-4 m (within 3e-4 m).
    assert!(
        (rev.gap_m - 1e-4).abs() < 3e-4,
        "revolute radial gap = {:.6} m, expected ~1e-4 m",
        rev.gap_m
    );

    // Lengthen pin to 0.09 m (no axial thrust shoulder, unmatched length) -> CylindricalJoint.
    if let Some(p) = asm.parts.iter_mut().find(|p| p.id == "pin_part") {
        p.features[0].kind = CadFeatureKind::PrimitiveCylinder {
            center: [0.30, 0.0, 0.0],
            axis: [0.0, 0.0, 1.0],
            radius: DimValue::Value(0.0100),
            height: DimValue::Value(0.09),
            segments: 24,
            op: FeatureOp::NewBody,
        };
    }
    let rels_cyl = detect_assembly_relations(&asm, 1e-3);
    let cyl = rels_cyl
        .iter()
        .find(|r| {
            r.kind == RelationKind::CylindricalJoint
                && ((r.instance_a == "housing" && r.instance_b == "pin")
                    || (r.instance_a == "pin" && r.instance_b == "housing"))
        })
        .unwrap_or_else(|| {
            panic!("expected CylindricalJoint for long sliding pin; got {rels_cyl:?}")
        });
    assert!(
        cyl.axis[2].abs() > 0.99,
        "cylindrical joint axis should align with Z, got {:?}",
        cyl.axis
    );
}

#[test]
fn cad_link_surgical_case_sweep_preserves_bcs_and_updates_mass() {
    let (w, h, rho, g, f_ext) = (0.05_f64, 0.04_f64, 7850.0_f64, 9.81_f64, 50.0_f64);
    let (l0, l1) = (0.20_f64, 0.40_f64);

    // 1. Author parametric SolidCraft bar and convert to Project (populates CadLink on body & GeometryAsset).
    let mut host = SolidCraftHost::new("SweepBar");
    host.add_parameter("bar_len", "200 mm", "mm", "Bar length")
        .expect("add bar_len");
    host.execute(
        "solid.box",
        json!({
            "length": "bar_len",
            "width": 50.0,
            "height": 40.0,
            "center": [0.0, 0.0, 0.0],
            "operation": "new",
            "body_name": "Beam"
        }),
    )
    .expect("solid.box");

    let mut asm = host_to_assembly_asset(&mut host, "SweepAsm", Some("steel_s355"));
    asm.instances[0].fixed = false;
    let beam_inst_id = asm.instances[0].id.clone();
    asm.joints.push(AssemblyJoint {
        id: "anchor_fixed".into(),
        name: "Anchor".into(),
        kind: JointKind::Fixed,
        part_a: None,
        part_b: beam_inst_id,
        frame_origin: [0.0, 0.0, 0.0],
        axis: [0.0, 0.0, 1.0],
        axis_b: None,
        limits: None,
        motor: None,
        offset_param: None,
        source_mate: "solidcraft:fixed".into(),
    });

    let mats = find_builtin_material("steel_s355")
        .into_iter()
        .collect::<Vec<_>>();
    let crep = convert_assembly_to_project(&asm, &mats, &ConvertOptions::default())
        .expect("convert_assembly_to_project");
    let mut project = crep.project;

    // 2. Attach an external vertical load BC ("TipLoad") to the converted body to verify BCs survive sweeps.
    let beam_id = project
        .components
        .iter()
        .find(|c| c.kind == "body")
        .expect("converted body")
        .id;
    let beam_name = project.comp(beam_id).unwrap().name.clone();
    assert!(
        project.comp(beam_id).unwrap().cad_link.is_some(),
        "converted body must carry a CadLink"
    );

    let load_id = project.add("force", [320.0, 140.0]);
    project.rename(load_id, "TipLoad");
    if let Some(c) = project.comp_mut(load_id) {
        c.params.insert("type".into(), Value::Choice("Force".into()));
        c.params.insert("dir".into(), Value::Vec3([0.0, 0.0, -f_ext]));
        c.params.insert("point".into(), Value::Vec3([0.0, 0.0, 0.0]));
        c.params
            .insert("fn".into(), Value::Func(FnSpec::Const { v: 1.0 }));
    }
    project.connect_auto((load_id, "to"), (beam_id, "frame"));

    // Configure two parametric cases: Case 0 (L = 0.20 m) and Case 1 (L = 0.40 m, doubled).
    project.cases.cases = vec![
        Case { name: "L=0.20m".into(), active: true },
        Case { name: "L=0.40m".into(), active: true },
    ];
    let p_len = project
        .cases
        .params
        .iter_mut()
        .find(|cp| cp.name == "bar_len")
        .expect("exposed bar_len case parameter");
    p_len.values = vec![l0, l1];

    project.study.kind = StudyKind::Transient;
    project.study.integrator = Integrator::EulerImplicit;
    project.study.t_end = 0.04;
    project.study.dt = 1e-2;
    project.study.out_dt = 1e-2;
    project.study.gravity = [0.0, 0.0, -g];

    let errs = validation_errors(&project);
    assert!(errs.is_empty(), "sweep project validation errors: {errs:?}");

    let n_comps_orig = project.components.len();
    let n_conns_orig = project.connections.len();

    // 3. Direct surgical sync check for Case 0 vs Case 1.
    let mut p0 = project.clone();
    let mut p1 = project.clone();
    let rep0 = sync_assemblies_for_case(&mut p0, 0).expect("sync case 0");
    let rep1 = sync_assemblies_for_case(&mut p1, 1).expect("sync case 1");
    assert_eq!(rep0.assemblies_synced, 1);
    assert_eq!(rep1.assemblies_synced, 1);
    assert!(rep0.geometries_updated >= 1 && rep1.geometries_updated >= 1);
    assert!(rep0.components_updated >= 1 && rep1.components_updated >= 1);

    // Existing components and connections (including user TipLoad BC) must remain intact.
    for (label, ps) in [("case 0", &p0), ("case 1", &p1)] {
        assert_eq!(ps.components.len(), n_comps_orig, "{label}: component count changed");
        assert_eq!(ps.connections.len(), n_conns_orig, "{label}: connection count changed");
        assert!(
            ps.components.iter().any(|c| c.name == "TipLoad"),
            "{label}: TipLoad BC was lost"
        );
    }

    let read_mass_inertia = |p: &omp::model::Project| -> (f64, [f64; 3]) {
        let c = p
            .components
            .iter()
            .find(|c| c.name == beam_name)
            .expect("beam component");
        let m = match c.params.get("mass") {
            Some(Value::Num(v)) => *v,
            other => panic!("unexpected mass: {other:?}"),
        };
        let inertia = match c.params.get("inertia") {
            Some(Value::Vec3(v)) => *v,
            other => panic!("unexpected inertia: {other:?}"),
        };
        (m, inertia)
    };

    let (m0, i0) = read_mass_inertia(&p0);
    let (m1, i1) = read_mass_inertia(&p1);
    let m0_exact = rho * l0 * w * h;
    let m1_exact = rho * l1 * w * h;
    let izz0_exact = m0_exact * (l0 * l0 + w * w) / 12.0;
    let izz1_exact = m1_exact * (l1 * l1 + w * w) / 12.0;
    let ixx0_exact = m0_exact * (w * w + h * h) / 12.0;
    let ixx1_exact = m1_exact * (w * w + h * h) / 12.0;

    assert_rel_close(m0, m0_exact, 1e-3, "Case 0 synced mass");
    assert_rel_close(m1, m1_exact, 1e-3, "Case 1 synced mass");
    assert_rel_close(m1 / m0, 2.0, 1e-3, "doubling length must double mass");
    assert_rel_close(i0[0], ixx0_exact, 1e-3, "Case 0 synced Ixx");
    assert_rel_close(i1[0], ixx1_exact, 1e-3, "Case 1 synced Ixx");
    assert_rel_close(i0[2], izz0_exact, 1e-3, "Case 0 synced Izz");
    assert_rel_close(i1[2], izz1_exact, 1e-3, "Case 1 synced Izz");

    // 4. End-to-end Chrono `run_case` verification: Anchor reaction |F| = m_k * g + F_ext.
    let cancel = AtomicBool::new(false);
    let r0 = run_case(&project, 0, &cancel, &mut |_| {});
    assert!(r0.error.is_none(), "Case 0 run_case failed: {:?}", r0.error);
    let r1 = run_case(&project, 1, &cancel, &mut |_| {});
    assert!(r1.error.is_none(), "Case 1 run_case failed: {:?}", r1.error);

    let f0 = last(&r0, "Anchor", "reaction |F|");
    let f1 = last(&r1, "Anchor", "reaction |F|");
    let f0_exact = m0_exact * g + f_ext;
    let f1_exact = m1_exact * g + f_ext;
    assert_rel_close(f0, f0_exact, 5e-3, "Case 0 Anchor static reaction |F|");
    assert_rel_close(f1, f1_exact, 5e-3, "Case 1 Anchor static reaction |F|");
    assert_rel_close(
        f1 - f0,
        (m1_exact - m0_exact) * g,
        5e-3,
        "Anchor reaction delta across doubled length",
    );
}

#[test]
fn external_script_source_defaults_to_cached_without_opt_in() {
    // Ensure opt-in flag is explicitly off (default policy).
    set_allow_cad_scripts(false);
    assert!(
        !cad_scripts_allowed(),
        "external CAD scripts must be disabled by default when OMP_ALLOW_CAD_SCRIPTS is unset"
    );

    // Export a real 60 x 40 x 20 mm STEP box via SolidCraft to use as cached_bytes_b64.
    let mut host = SolidCraftHost::new("CachedStepBox");
    host.add_box_si(0.06, 0.04, 0.02, [0.0, 0.0, 0.0], "new")
        .expect("add_box_si");
    let pid = std::process::id();
    let step_tmp = std::env::temp_dir().join(format!("omp_ext_script_cache_{pid}.step"));
    host.export_step(&step_tmp.to_string_lossy())
        .expect("export_step");
    let step_bytes = std::fs::read(&step_tmp).expect("read exported STEP");
    let _ = std::fs::remove_file(&step_tmp);
    assert!(!step_bytes.is_empty(), "STEP payload must be non-empty");

    // Create a sentinel script on disk that would create a marker file and exit non-zero if ever run.
    let marker_path = std::env::temp_dir().join(format!("omp_ext_script_marker_{pid}.txt"));
    let script_path = std::env::temp_dir().join(format!("omp_ext_script_sentinel_{pid}.py"));
    let _ = std::fs::remove_file(&marker_path);
    std::fs::write(
        &script_path,
        format!(
            "open(r'{}', 'w').write('EXECUTED')\nraise SystemExit(99)\n",
            marker_path.display()
        ),
    )
    .expect("write sentinel script");

    let cached_src = ExternalScriptSource {
        script_path: script_path.to_string_lossy().to_string(),
        params: BTreeMap::from([("L".to_string(), "0.06".to_string())]),
        format: ExternalCadFormat::Step,
        cached_bytes_b64: Some(base64_encode(&step_bytes)),
    };

    // 1. Direct resolver returns cached bytes without spawning the script.
    let (resolved_bytes, ext, warnings) =
        resolve_external_script_source(&cached_src, &empty_env())
            .expect("cached ExternalScriptSource should resolve without opt-in");
    assert_eq!(ext, "step");
    assert_eq!(resolved_bytes, step_bytes);
    assert!(
        warnings.iter().any(|w| w.contains("cached_bytes_b64")),
        "expected cached fallback warning, got {warnings:?}"
    );
    assert!(
        !marker_path.exists(),
        "external script must NOT be executed when opt-in is disabled"
    );

    // 2. Full GeometryAsset evaluation uses the cached STEP and recovers exact box volume.
    let mut asset = GeometryAsset {
        id: 1,
        name: "CachedExternalBox".into(),
        dim: GeomDim::D3,
        external_script: Some(cached_src),
        ..Default::default()
    };
    let outcome = eval_asset(&asset, &empty_env(), None).expect("eval_asset with cached STEP");
    assert!(!outcome.preview.verts.is_empty() && !outcome.preview.tris.is_empty());
    let v_exact = 0.06 * 0.04 * 0.02;
    assert_rel_close(
        outcome.preview.props.volume,
        v_exact,
        2e-3,
        "cached STEP volume",
    );
    assert!(
        !marker_path.exists(),
        "eval_asset must NOT execute external script when opt-in is disabled"
    );

    // 3. Without cached_bytes_b64 and without opt-in, resolution must refuse with a clear error.
    asset.external_script.as_mut().unwrap().cached_bytes_b64 = None;
    let err = resolve_external_script_source(asset.external_script.as_ref().unwrap(), &empty_env())
        .expect_err("ExternalScriptSource without cache or opt-in must error");
    assert!(
        err.contains("disabled") && err.contains("cached_bytes_b64"),
        "unexpected error message: {err}"
    );
    assert!(!marker_path.exists(), "marker file must still not exist");

    let _ = std::fs::remove_file(&script_path);
    let _ = std::fs::remove_file(&marker_path);
}

#[test]
fn simready_kit_all_assets_pass_physics_report_and_port_mating() {
    assert_eq!(
        KIT_CATALOG.len(),
        27,
        "expected 27 parametric industrial kit assets in KIT_CATALOG"
    );

    let empty_ov = BTreeMap::new();
    for entry in KIT_CATALOG {
        let (asm, meta) =
            build_kit_asset(entry.id, SizePreset::Default, &empty_ov, Transform3D::identity())
                .unwrap_or_else(|e| panic!("build_kit_asset('{}') failed: {e}", entry.id));

        let report = verify_asset_physics_report(&asm, &meta);
        assert!(
            report.meets_criteria,
            "kit asset '{}' did not meet physics criteria: mass={:.2}/{:.2} kg, inter={}, joints={}/{}, notes={:?}",
            entry.id,
            report.total_mass_kg,
            report.target_mass_kg,
            report.interference_count,
            report.joints_within_limits,
            report.joint_count,
            report.notes
        );
        assert!(
            report.total_mass_kg.is_finite() && report.total_mass_kg > 0.0,
            "kit asset '{}' must have positive finite mass, got {}",
            entry.id,
            report.total_mass_kg
        );
        assert_eq!(
            report.interference_count, 0,
            "kit asset '{}' has {} solid interferences",
            entry.id, report.interference_count
        );
        assert_eq!(
            report.joints_within_limits, report.joint_count,
            "kit asset '{}' has joints outside travel limits",
            entry.id
        );

        // Verify every part mesh is watertight and yields positive mass and SPD inertia.
        for part in &asm.parts {
            let solid = evaluate_part(part, &empty_ov).unwrap_or_else(|e| {
                panic!("evaluate_part('{}.{}') failed: {e}", entry.id, part.id)
            });
            let (_healed, hrep) = heal_mesh(&solid, 1e-6);
            assert!(
                hrep.is_watertight,
                "kit asset '{}' part '{}' mesh is not watertight (open={}, non_manifold={})",
                entry.id, part.id, hrep.open_boundary_edges, hrep.non_manifold_edges
            );
            let rho = material_density_kg_m3(part.material_id.as_deref());
            let mp = compute_mass_props(&solid, rho);
            assert!(
                mp.mass.is_finite() && mp.mass > 0.0,
                "kit asset '{}' part '{}' non-positive mass {}",
                entry.id,
                part.id,
                mp.mass
            );
            assert!(
                is_inertia_spd(mp.inertia_com),
                "kit asset '{}' part '{}' inertia tensor is not SPD: {:?}",
                entry.id,
                part.id,
                mp.inertia_com
            );
        }
    }

    // Spot-check Small and Large presets on 3 representative assets across categories.
    for id in ["cobot_6axis", "mdr_accumulation_conveyor", "cnc_vmc_3axis"] {
        let (asm_s, meta_s) =
            build_kit_asset(id, SizePreset::Small, &empty_ov, Transform3D::identity())
                .unwrap_or_else(|e| panic!("Small preset '{id}': {e}"));
        let rep_s = verify_asset_physics_report(&asm_s, &meta_s);
        assert!(
            rep_s.meets_criteria,
            "Small preset '{id}' did not meet criteria: {:?}",
            rep_s.notes
        );

        let (asm_l, meta_l) =
            build_kit_asset(id, SizePreset::Large, &empty_ov, Transform3D::identity())
                .unwrap_or_else(|e| panic!("Large preset '{id}': {e}"));
        let rep_l = verify_asset_physics_report(&asm_l, &meta_l);
        assert!(
            rep_l.meets_criteria,
            "Large preset '{id}' did not meet criteria: {:?}",
            rep_l.notes
        );
        assert!(
            rep_l.total_mass_kg > rep_s.total_mass_kg,
            "'{id}': Large preset mass ({:.2} kg) must exceed Small preset mass ({:.2} kg)",
            rep_l.total_mass_kg,
            rep_s.total_mass_kg
        );
    }

    // Verify exact SE(3) port mating (`connect_assembly_ports`) with arbitrary initial poses.
    let pose_a = Transform3D::from_pos_rpy([1.2, -0.5, 0.0], [0.0, 0.0, 0.45]);
    let pose_b = Transform3D::from_pos_rpy([-2.0, 1.5, 0.3], [0.15, -0.25, 1.1]);
    let (asm_a, meta_a) =
        build_kit_asset("mdr_accumulation_conveyor", SizePreset::Default, &empty_ov, pose_a)
            .expect("build conveyor A");
    let (mut asm_b, meta_b) =
        build_kit_asset("powered_belt_conveyor", SizePreset::Default, &empty_ov, pose_b)
            .expect("build conveyor B");

    let delta = connect_assembly_ports(
        &asm_a,
        &meta_a,
        "conveyor_out",
        &mut asm_b,
        &meta_b,
        "conveyor_in",
    )
    .expect("connect_assembly_ports");
    let meta_b_mated = meta_b.transformed(&delta);

    let pa = meta_a.port("conveyor_out").expect("port A");
    let pb = meta_b_mated.port("conveyor_in").expect("mated port B");
    let origin_err = vec_dist(pa.pos_m, pb.pos_m);
    assert!(
        origin_err < 1e-9,
        "mated port origin mismatch {origin_err:.3e} m (A={:?}, B={:?})",
        pa.pos_m,
        pb.pos_m
    );
    let normal_dot = vec_dot(pa.normal, pb.normal);
    assert!(
        normal_dot <= -1.0 + 1e-9,
        "mated port normals must be anti-parallel: n_A . n_B' = {normal_dot:.12}"
    );
    let up_dot = vec_dot(pa.up, pb.up);
    assert!(
        up_dot >= 1.0 - 1e-9,
        "mated port up vectors must align: u_A . u_B' = {up_dot:.12}"
    );
}
