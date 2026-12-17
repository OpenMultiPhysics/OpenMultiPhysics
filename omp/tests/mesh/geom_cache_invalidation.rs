//! Geometry preview & mesh cache invalidation:
//! 1. Case sweep with `[L]` parametric geometry (`L = 0.4 m -> 0.8 m`): verifies `eval_preview`,
//!    `mesh_asset`, and a full static cantilever run (`w_tip = P L^3 / (3 E I)`, 8x ratio for
//!    doubled length) invalidate caches and update dimensions/deflection.
//! 2. `Extrude2D` with `ExtrudeTarget::Profile { asset_id }`: mutating the referenced 2D profile
//!    asset (0.2 x 0.2 -> 0.4 x 0.2, volume 0.02 -> 0.04 m^3) OR sweeping a parameter `[W]` used
//!    only inside that 2D profile asset invalidates `eval_preview` and `mesh_asset_with_assets`.

use crate::common::*;
use omp::fe::Plane;
use omp::fe::geom::{cross, dot, sub};
use omp::fe::select::DEFAULT_CREASE_ANGLE;
use omp::geom::eval::{case_env, empty_env, eval_preview, referenced_params_with_assets};
use omp::geom::mesh::{mesh_asset, mesh_asset_ready, mesh_asset_ready_with_assets, mesh_asset_with_assets};
use omp::geom::{
    BoolOpOrMod, ExtrudeTarget, GeomDim, GeomFeature, GeomOp, GeometryAsset, MeshSpec, ParamNum, v2_num, v3_num,
};
use omp::model::{Case, CaseParam, CaseSetup};

fn tet_mesh_volume(m: &fe::Mesh) -> f64 {
    m.elems
        .iter()
        .map(|e| {
            tet_volume(m.nodes[e[0] as usize], m.nodes[e[1] as usize], m.nodes[e[2] as usize], m.nodes[e[3] as usize])
        })
        .sum()
}

fn hex_mesh_volume(m: &fe::Mesh) -> f64 {
    let mut total = 0.0;
    for e in &m.elems {
        let mut c = [0.0; 3];
        for &nid in &e[..8] {
            for k in 0..3 {
                c[k] += m.nodes[nid as usize][k] / 8.0;
            }
        }
        for f in ElemShape::Hex8.faces() {
            let (a, b, d, g) = (
                m.nodes[e[f[0]] as usize],
                m.nodes[e[f[1]] as usize],
                m.nodes[e[f[2]] as usize],
                m.nodes[e[f[3]] as usize],
            );
            let fc = [
                0.25 * (a[0] + b[0] + d[0] + g[0]),
                0.25 * (a[1] + b[1] + d[1] + g[1]),
                0.25 * (a[2] + b[2] + d[2] + g[2]),
            ];
            total += dot(sub(fc, c), cross(sub(b, a), sub(d, b))) / 3.0;
        }
    }
    total
}

#[test]
fn geom_cache_invalidates_on_case_sweep() {
    let cases = CaseSetup {
        cases: vec![Case { name: "Short".into(), active: true }, Case { name: "Long".into(), active: true }],
        params: vec![CaseParam {
            name: "L".into(),
            unit: "m".into(),
            description: "bar length".into(),
            values: vec![0.4, 0.8],
        }],
        choice_params: vec![],
    };

    let bar = GeometryAsset {
        id: 1,
        name: "ParamBar".into(),
        dim: GeomDim::D3,
        plane: Plane::default(),
        features: vec![GeomFeature {
            id: 1,
            name: "Bar".into(),
            enabled: true,
            op: BoolOpOrMod::Union,
            region: None,
            shape: GeomOp::Box {
                center: [ParamNum::Expr("0.5 * L".into()), ParamNum::Num(0.0), ParamNum::Num(0.0)],
                size: [ParamNum::Expr("L".into()), ParamNum::Num(0.1), ParamNum::Num(0.1)],
                rot_deg: v3_num([0.0; 3]),
            },
        }],
        regions: Vec::new(),
        interfaces: Vec::new(),
        mesh_spec: Some(MeshSpec {
            enabled: true,
            shape: ElemShape::Hex8,
            preset: None,
            size: 0.05,
            min_size: 0.05,
            growth: 1.3,
            auto_refine: true,
            crease_angle: DEFAULT_CREASE_ANGLE,
            ext: Default::default(),
        }),
        node_overrides: Vec::new(),
        next_feature_id: 1,
        cad_link: None,
        cad_source: None,
        persistent_face_names: Vec::new(),
        external_script: None,
    };

    let env0 = case_env(&cases, 0);
    let env1 = case_env(&cases, 1);

    let p0 = eval_preview(&bar, &env0, None).unwrap();
    let m0 = mesh_asset(&bar, &env0).unwrap();
    assert!(rel(p0.props.volume, 0.004) < 1e-6, "case 0 preview vol {}", p0.props.volume);
    assert!(rel(hex_mesh_volume(&m0), 0.004) < 1e-9, "case 0 mesh vol");
    assert!((m0.bbox().hi[0] - 0.4).abs() < 1e-9);

    // Before meshing case 1, mesh_asset_ready for env1 must be a cache miss
    assert!(mesh_asset_ready(&bar, &env1).is_none(), "case 1 should not hit case 0 mesh cache");

    let p1 = eval_preview(&bar, &env1, None).unwrap();
    let m1 = mesh_asset(&bar, &env1).unwrap();
    assert!(rel(p1.props.volume, 0.008) < 1e-6, "case 1 preview vol {}", p1.props.volume);
    assert!(rel(hex_mesh_volume(&m1), 0.008) < 1e-9, "case 1 mesh vol");
    assert!((m1.bbox().hi[0] - 0.8).abs() < 1e-9);
    assert!(m1.elems.len() > m0.elems.len());

    // End-to-end static cantilever sweep using [L] on fe_line (Euler-Bernoulli: w_tip = P L^3 / (3 E I))
    let (w, e_mod, f_tip) = (0.04, 2.1e11, 50.0);
    let mut bld = B::new("ParamCantilever", "");
    let bm = bld.add(
        "fe_line",
        "Beam",
        300.0,
        100.0,
        &[
            ("element", ch("Euler beam")),
            ("wy", n(w)),
            ("wz", n(w)),
            ("E", n(e_mod)),
            ("nu", n(0.0)),
            ("rho", n(7800.0)),
            ("gravity", b(false)),
        ],
    );
    let beam_asset = GeometryAsset {
        id: 1,
        name: "BeamLine".into(),
        dim: GeomDim::D1,
        plane: Plane::default(),
        features: vec![GeomFeature {
            id: 1,
            name: "Line".into(),
            enabled: true,
            op: BoolOpOrMod::Union,
            region: None,
            shape: GeomOp::Line {
                a: v3_num([0.0; 3]),
                b: [ParamNum::Expr("L".into()), ParamNum::Num(0.0), ParamNum::Num(0.0)],
            },
        }],
        regions: Vec::new(),
        interfaces: vec![
            near_iface("end A", [0.0; 3]),
            GeomInterfaceDef {
                name: "end B".into(),
                entity_kind: omp::geom::GeomEntityKind::Point,
                selectors: vec![GeomSelector::Plane { point: [0.0, 0.0, 0.0], normal: [1.0, 0.0, 0.0], tol: 1e-6 }],
                surface_only: true,
                frame_axis: None,
                default_domain: None,
            },
        ],
        mesh_spec: Some(MeshSpec {
            enabled: true,
            shape: ElemShape::Seg2,
            preset: None,
            size: 0.05,
            min_size: 0.05,
            growth: 1.3,
            auto_refine: true,
            crease_angle: DEFAULT_CREASE_ANGLE,
            ext: Default::default(),
        }),
        node_overrides: Vec::new(),
        next_feature_id: 1,
        cad_link: None,
        cad_source: None,
        persistent_face_names: Vec::new(),
        external_script: None,
    };
    let mut beam_asset = beam_asset;
    // end B at x >= 0.39 using Box selector covering both L=0.4 and L=0.8 tips (wait: Plane wouldn't match L=0.8!)
    beam_asset.interfaces[1].selectors = vec![GeomSelector::Nearest { point: [10.0, 0.0, 0.0] }];
    bld.set_geom(bm, beam_asset);
    bld.fix(bm, "end A", 100.0, 100.0);
    let fz = bld.add(
        "force",
        "TipLoad",
        500.0,
        100.0,
        &[("dir", v3(0.0, 0.0, -f_tip)), ("fn", f(FnSpec::Const { v: 1.0 }))],
    );
    bld.con(fz, "to", bm, "end B");
    let mut proj = bld.p;
    static_study(&mut proj);
    proj.study.static_nonlinear = false;
    proj.cases = cases;

    let r0 = run(&proj, 0);
    let r1 = run(&proj, 1);
    let uz0 = last(&r0, "Beam", "end B displacement z").abs();
    let uz1 = last(&r1, "Beam", "end B displacement z").abs();
    let iz = w.powi(4) / 12.0;
    let exp0 = f_tip * 0.4f64.powi(3) / (3.0 * e_mod * iz);
    let exp1 = f_tip * 0.8f64.powi(3) / (3.0 * e_mod * iz);
    assert!(rel(uz0, exp0) < 0.01, "case 0 tip deflection {uz0} vs {exp0}");
    assert!(rel(uz1, exp1) < 0.01, "case 1 tip deflection {uz1} vs {exp1}");
    assert!(rel(uz1 / uz0, 8.0) < 0.01, "L^3 scaling ratio {} vs 8.0", uz1 / uz0);
}

#[test]
fn geom_cache_invalidates_on_extrude_profile_mutation_and_param() {
    let env = empty_env();
    let profile_id = 10u32;
    let extrude_id = 11u32;

    let mut assets = vec![
        GeometryAsset {
            id: profile_id,
            name: "Prof2D".into(),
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
                    size: [ParamNum::Num(0.2), ParamNum::Num(0.2)],
                    angle_deg: ParamNum::Num(0.0),
                },
            }],
            regions: Vec::new(),
            interfaces: Vec::new(),
            mesh_spec: None,
            node_overrides: Vec::new(),
            next_feature_id: 1,
            cad_link: None,
            cad_source: None,
            persistent_face_names: Vec::new(),
            external_script: None,
        },
        GeometryAsset {
            id: extrude_id,
            name: "Extruded3D".into(),
            dim: GeomDim::D3,
            plane: Plane::default(),
            features: vec![GeomFeature {
                id: 1,
                name: "Pad".into(),
                enabled: true,
                op: BoolOpOrMod::Union,
                region: None,
                shape: GeomOp::Extrude2D {
                    profile: Box::new(ExtrudeTarget::Profile { asset_id: profile_id, profile: None }),
                    origin: v3_num([0.0; 3]),
                    rot_deg: v3_num([0.0; 3]),
                    dir: v3_num([0.0, 0.0, 0.5]),
                },
            }],
            regions: Vec::new(),
            interfaces: Vec::new(),
            mesh_spec: Some(MeshSpec {
                enabled: true,
                shape: ElemShape::Tet4,
                preset: None,
                size: 0.06,
                min_size: 0.04,
                growth: 1.4,
                auto_refine: true,
                crease_angle: DEFAULT_CREASE_ANGLE,
                ext: Default::default(),
            }),
            node_overrides: Vec::new(),
            next_feature_id: 1,
            cad_link: None,
            cad_source: None,
            persistent_face_names: Vec::new(),
            external_script: None,
        },
    ];

    // 1. Evaluate & mesh initial 0.2 x 0.2 x 0.5 profile extrusion (V = 0.02 m^3)
    let prev1 = eval_preview(&assets[1], &env, Some(&assets)).unwrap();
    let mesh1 = mesh_asset_with_assets(&assets[1], &env, Some(&assets), None).unwrap();
    let v_tol1 = if prev1.used_occt { 1e-6 } else { 0.06 };
    assert!(rel(prev1.props.volume, 0.02) < v_tol1, "initial preview vol {}", prev1.props.volume);
    assert!(rel(tet_mesh_volume(&mesh1), 0.02) < 0.02, "initial mesh vol {}", tet_mesh_volume(&mesh1));
    assert!((mesh1.bbox().hi[0] - 0.1).abs() < 1e-4);

    // 2. Mutate ONLY the 2D profile asset (0.2 x 0.2 -> 0.4 x 0.2, V = 0.04 m^3)
    assets[0].features[0].shape = GeomOp::Rect {
        center: v2_num([0.0, 0.0]),
        size: [ParamNum::Num(0.4), ParamNum::Num(0.2)],
        angle_deg: ParamNum::Num(0.0),
    };
    assert!(
        mesh_asset_ready_with_assets(&assets[1], &env, Some(&assets)).is_none(),
        "mutating referenced Profile asset must miss mesh cache"
    );
    let prev2 = eval_preview(&assets[1], &env, Some(&assets)).unwrap();
    let mesh2 = mesh_asset_with_assets(&assets[1], &env, Some(&assets), None).unwrap();
    assert!(rel(prev2.props.volume, 0.04) < v_tol1, "mutated preview vol {}", prev2.props.volume);
    assert!(rel(tet_mesh_volume(&mesh2), 0.04) < 0.02, "mutated mesh vol {}", tet_mesh_volume(&mesh2));
    assert!((mesh2.bbox().hi[0] - 0.2).abs() < 1e-4, "expected x_max=0.2, got {}", mesh2.bbox().hi[0]);

    // 3. Parameter [W] referenced ONLY inside the 2D profile asset
    assets[0].features[0].shape = GeomOp::Rect {
        center: v2_num([0.0, 0.0]),
        size: [ParamNum::Expr("W".into()), ParamNum::Num(0.2)],
        angle_deg: ParamNum::Num(0.0),
    };
    assert_eq!(
        referenced_params_with_assets(&assets[1], Some(&assets)),
        vec!["W".to_string()],
        "referenced_params_with_assets must recurse into Profile asset"
    );

    let cases = CaseSetup {
        cases: vec![Case { name: "Narrow".into(), active: true }, Case { name: "Wide".into(), active: true }],
        params: vec![CaseParam {
            name: "W".into(),
            unit: "m".into(),
            description: "profile width".into(),
            values: vec![0.2, 0.5],
        }],
        choice_params: vec![],
    };
    let env_a = case_env(&cases, 0);
    let env_b = case_env(&cases, 1);
    let ma = mesh_asset_with_assets(&assets[1], &env_a, Some(&assets), None).unwrap();
    assert!(
        mesh_asset_ready_with_assets(&assets[1], &env_b, Some(&assets)).is_none(),
        "sweeping profile-only param [W] must miss mesh cache"
    );
    let mb = mesh_asset_with_assets(&assets[1], &env_b, Some(&assets), None).unwrap();
    assert!(rel(tet_mesh_volume(&ma), 0.02) < 0.02, "W=0.2 mesh vol {}", tet_mesh_volume(&ma));
    assert!(rel(tet_mesh_volume(&mb), 0.05) < 0.02, "W=0.5 mesh vol {}", tet_mesh_volume(&mb));
    assert!((mb.bbox().hi[0] - 0.25).abs() < 1e-4);
}
