//! Subassembly lifecycle with GeometryAssets and `CompoundPartition`:
//! Exercises `export_def`, `import` (with asset ID remapping), `flatten`, and `explode` on a
//! subassembly whose `fe_solid` binds a `GeometryAsset` containing an `ExtrudeTarget::Profile`
//! reference and a `CompoundPartition { targets: [10, 20] }` modifier, alongside an unrelated
//! asset with `id = 10` in `Project::geometries`.
//!
//! Verifies:
//! - `export_def` bundles only the subassembly's referenced assets (`Profile` + `PartWithPartition`),
//!   NOT the unrelated asset #10 (`CompoundPartition.targets` are feature IDs, not asset IDs).
//! - `import` remaps `GeomRef::asset_id` and `ExtrudeTarget::Profile { asset_id }` into the target
//!   project while keeping `CompoundPartition.targets == [10, 20]` intact.
//! - `flatten` and `explode` specialize geometry assets, preserve `CompoundPartition.targets`,
//!   and produce valid flattened/exploded projects that pass `validate` and `eval_preview`.

use crate::common::*;
use omp::fe::Plane;
use omp::geom::eval::{case_env, eval_preview};
use omp::geom::sync::sync_geometries;
use omp::geom::{
    BoolOpOrMod, ExtrudeTarget, GeomDim, GeomEntityKind, GeomFeature, GeomInterfaceDef, GeomOp,
    GeomRef, GeomSelector, GeometryAsset, MeshSpec, ParamNum, v2_num, v3_num,
};
use omp::library::Domain;
use omp::model::Component;
use omp::subassembly as sub;
use omp::validate::validate;

fn find_partition_targets(asset: &GeometryAsset) -> &[u32] {
    asset
        .features
        .iter()
        .find_map(|f| match &f.shape {
            GeomOp::CompoundPartition { targets } => Some(targets.as_slice()),
            _ => None,
        })
        .expect("missing CompoundPartition feature")
}

#[test]
fn geom_subassembly_flatten_explode_export_import_with_compound_partition() {
    let p = B::new("GeomSubModel", "").p;
    let prof_asset = GeometryAsset {
        id: 1,
        name: "SubProfile2D".into(),
        dim: GeomDim::D2,
        plane: Plane::default(),
        features: vec![GeomFeature {
            id: 1,
            name: "ProfRect".into(),
            enabled: true,
            op: BoolOpOrMod::Union,
            region: None,
            shape: GeomOp::Rect {
                center: v2_num([0.0, 0.0]),
                size: [ParamNum::Expr("W_sub".into()), ParamNum::Num(0.1)],
                angle_deg: ParamNum::Num(0.0),
            },
        }],
        regions: Vec::new(),
        interfaces: Vec::new(),
        mesh_spec: None,
        node_overrides: Vec::new(),
        next_feature_id: 1,
        cad_link: None,
        external_script: None,
    };

    // Feature IDs 10 and 20 match an unrelated dummy asset ID (10) to catch feature-vs-asset ID confusion.
    let part_asset = GeometryAsset {
        id: 2,
        name: "PartitionedSolid".into(),
        dim: GeomDim::D3,
        plane: Plane::default(),
        features: vec![
            GeomFeature {
                id: 10,
                name: "BaseBox".into(),
                enabled: true,
                op: BoolOpOrMod::Union,
                region: None,
                shape: GeomOp::Box {
                    center: v3_num([0.0, 0.0, 0.1]),
                    size: v3_num([0.4, 0.2, 0.2]),
                    rot_deg: v3_num([0.0; 3]),
                },
            },
            GeomFeature {
                id: 20,
                name: "RibExtrude".into(),
                enabled: true,
                op: BoolOpOrMod::Union,
                region: None,
                shape: GeomOp::Extrude2D {
                    profile: Box::new(ExtrudeTarget::Profile {
                        asset_id: 1,
                        profile: None,
                    }),
                    origin: v3_num([0.0, 0.0, 0.0]),
                    rot_deg: v3_num([0.0; 3]),
                    dir: v3_num([0.0, 0.0, 0.2]),
                },
            },
            GeomFeature {
                id: 30,
                name: "Split".into(),
                enabled: true,
                op: BoolOpOrMod::Partition,
                region: None,
                shape: GeomOp::CompoundPartition { targets: vec![10, 20] },
            },
        ],
        regions: Vec::new(),
        interfaces: vec![GeomInterfaceDef {
            name: "left".into(),
            entity_kind: GeomEntityKind::Face,
            selectors: vec![GeomSelector::Plane {
                point: [-0.2, 0.0, 0.1],
                normal: [1.0, 0.0, 0.0],
                tol: 1e-4,
            }],
            surface_only: true,
            frame_axis: None,
            default_domain: Some(Domain::Mech),
        }],
        mesh_spec: Some(MeshSpec {
            enabled: true,
            shape: ElemShape::Tet4,
            size: 0.08,
            min_size: 0.04,
            growth: 1.4,
            ..Default::default()
        }),
        node_overrides: Vec::new(),
        next_feature_id: 30,
        cad_link: None,
        external_script: None,
    };

    let unrelated_asset = GeometryAsset {
        id: 10,
        name: "UnrelatedAsset10".into(),
        dim: GeomDim::D3,
        plane: Plane::default(),
        features: vec![GeomFeature {
            id: 1,
            name: "Dummy".into(),
            enabled: true,
            op: BoolOpOrMod::Union,
            region: None,
            shape: GeomOp::Sphere { center: v3_num([5.0, 5.0, 5.0]), radius: ParamNum::Num(0.1) },
        }],
        ..Default::default()
    };

    let mut p = p;
    p.geometries = vec![prof_asset, part_asset, unrelated_asset];
    p.next_geom_id = 11;

    let mut tmp_sub = Project::default();
    let cid = tmp_sub.add("fe_solid", [200.0, 100.0]);
    let mut fe_comp = tmp_sub.comp(cid).unwrap().clone();
    fe_comp.name = "Block".into();
    fe_comp.params.insert("physics".into(), Value::Choice("Elastic (corotational / ANCF)".into()));
    fe_comp.params.insert("element".into(), Value::Choice("Tetra 4 (corotational)".into()));
    fe_comp.params.insert("E".into(), Value::Num(2.1e11));
    fe_comp.params.insert("nu".into(), Value::Num(0.3));
    fe_comp.params.insert("rho".into(), Value::Num(7800.0));
    fe_comp.geom = Some(GeomRef {
        asset_id: 2,
        region: None,
        profile: None,
        interfaces: Vec::new(),
    });

    p.subs.push(sub::SubDef {
        name: "GeomSub".into(),
        description: String::new(),
        components: vec![fe_comp],
        connections: Vec::new(),
        notes: Vec::new(),
        next_id: 2,
        ports: vec![sub::SubPort {
            name: "fix".into(),
            comp: 1,
            interface: "left".into(),
            side: None,
        }],
        params: vec![sub::SubParam {
            name: "W_sub".into(),
            label: "Width".into(),
            help: String::new(),
            default: Value::Num(0.12),
            targets: Vec::new(),
        }],
        default_fidelity: String::new(),
        variants: Default::default(),
    });
    sync_geometries(&mut p);

    let inst1 = sub::add_instance(&mut p, "GeomSub", [300.0, 100.0], Some("Sub1")).unwrap();
    p.set(inst1, "W_sub", Value::Num(0.15));
    let inst2 = sub::add_instance(&mut p, "GeomSub", [300.0, 250.0], Some("Sub2")).unwrap();
    p.set(inst2, "W_sub", Value::Num(0.25));
    let fix1 = p.add("fixed_support", [100.0, 100.0]);
    let fix2 = p.add("fixed_support", [100.0, 250.0]);
    p.connect((fix1, "to"), (inst1, "fix"));
    p.connect((fix2, "to"), (inst2, "fix"));

    // 1. Export: must bundle Profile (id 1) and PartitionedSolid (id 2) only — NOT UnrelatedAsset10,
    //    and CompoundPartition.targets must remain [10, 20].
    let exported = sub::export_def(&p, "GeomSub").unwrap();
    assert_eq!(exported.geometries.len(), 2, "exported geometries: {:?}", exported.geometries.iter().map(|g| g.id).collect::<Vec<_>>());
    assert!(exported.geometries.iter().all(|g| g.id != 10), "unrelated asset #10 must not be exported");
    let exp_part = exported.geometries.iter().find(|g| g.name == "PartitionedSolid").unwrap();
    assert_eq!(find_partition_targets(exp_part), &[10, 20]);

    // 2. Import into another project that already owns IDs 1 and 2 (forcing asset ID remapping)
    let mut dst = Project::default();
    let d1 = dst.add_geometry(GeometryAsset { id: 1, name: "Existing1".into(), ..Default::default() });
    let d2 = dst.add_geometry(GeometryAsset { id: 2, name: "Existing2".into(), ..Default::default() });
    assert_eq!((d1, d2), (1, 2));

    let imported_name = sub::import(&mut dst, exported).unwrap();
    assert_eq!(imported_name, "GeomSub");
    let imp_prof = dst.geometries.iter().find(|g| g.name == "SubProfile2D").unwrap();
    let imp_part = dst.geometries.iter().find(|g| g.name == "PartitionedSolid").unwrap();
    assert!(imp_prof.id > 2 && imp_part.id > 2, "imported geometries should receive new IDs");
    // ExtrudeTarget::Profile must point to the remapped SubProfile2D ID, while CompoundPartition.targets stays [10, 20]
    match &imp_part.features[1].shape {
        GeomOp::Extrude2D { profile, .. } => match profile.as_ref() {
            ExtrudeTarget::Profile { asset_id, .. } => assert_eq!(*asset_id, imp_prof.id),
            other => panic!("expected Profile, got {other:?}"),
        },
        other => panic!("expected Extrude2D, got {other:?}"),
    }
    assert_eq!(find_partition_targets(imp_part), &[10, 20], "CompoundPartition.targets corrupted on import");
    let imp_def = dst.subs.iter().find(|d| d.name == "GeomSub").unwrap();
    assert_eq!(imp_def.components[0].geom.as_ref().unwrap().asset_id, imp_part.id);

    // 3. Flatten: specializes geometries per instance, preserves CompoundPartition.targets, passes validate
    let flat = sub::flatten(&p).unwrap();
    let flat_blocks: Vec<&Component> = flat
        .project
        .components
        .iter()
        .filter(|c| c.kind == "fe_solid")
        .collect();
    assert_eq!(flat_blocks.len(), 2);
    for blk in &flat_blocks {
        let aid = blk.geom.as_ref().unwrap().asset_id;
        let asset = flat.project.geometry(aid).unwrap();
        assert_eq!(find_partition_targets(asset), &[10, 20], "CompoundPartition.targets corrupted on flatten");
        let prev = eval_preview(asset, &case_env(&flat.project.cases, 0), Some(&flat.project.geometries)).unwrap();
        assert!(prev.props.volume > 0.0);
    }
    let flat_errs: Vec<String> = validate(&flat.project)
        .into_iter()
        .filter(|i| i.error)
        .map(|i| i.text(&flat.project))
        .collect();
    assert!(flat_errs.is_empty(), "flattened project validation errors: {flat_errs:?}");

    // 4. Explode: replaces Sub1 with its Block component, specializes asset, keeps targets == [10, 20]
    let mut exploded = p.clone();
    let new_ids = sub::explode(&mut exploded, inst1).unwrap();
    assert_eq!(new_ids.len(), 1);
    let ex_block = exploded.comp(new_ids[0]).unwrap();
    let ex_aid = ex_block.geom.as_ref().unwrap().asset_id;
    let ex_asset = exploded.geometry(ex_aid).unwrap();
    assert_eq!(find_partition_targets(ex_asset), &[10, 20], "CompoundPartition.targets corrupted on explode");
    let prev_ex = eval_preview(ex_asset, &case_env(&exploded.cases, 0), Some(&exploded.geometries)).unwrap();
    assert!(prev_ex.props.volume > 0.0);
    let ex_errs: Vec<String> = validate(&exploded)
        .into_iter()
        .filter(|i| i.error)
        .map(|i| i.text(&exploded))
        .collect();
    assert!(ex_errs.is_empty(), "exploded project validation errors: {ex_errs:?}");
}
