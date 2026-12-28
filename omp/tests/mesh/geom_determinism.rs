//! Multi-region 2D & 3D meshing determinism:
//! Meshes the same multi-region 2D (square + inner disk, Tri3 & Quad4) and 3D (box + inner
//! sphere, Tet4) `GeometryAsset`s twice from scratch (invalidating the mesh cache between calls,
//! plus direct `mesh_multiregion_2d` / `mesh_multiregion_3d` calls) and asserts identical
//! `mesh_topology_hash`, element connectivity, `elem_region`, and node coordinates.

use crate::common::*;
use omp::fe::Plane;
use omp::fe::geom::{Region, Solid};
use omp::fe::mesh2d::mesh_multiregion_2d;
use omp::fe::mesh3d::mesh_multiregion_3d;
use omp::fe::select::DEFAULT_CREASE_ANGLE;
use omp::geom::eval::empty_env;
use omp::geom::mesh::{invalidate_mesh_cache, mesh_asset, mesh_topology_hash};
use omp::geom::{
    BoolOpOrMod, GeomDim, GeomFeature, GeomOp, GeometryAsset, MeshSpec, ParamNum, RegionTag, v2_num, v3_num,
};

#[test]
fn geom_multiregion_determinism() {
    let env = empty_env();

    // 1. Multi-region 2D GeometryAsset (square + inner circle) meshed twice via mesh_asset
    let asset_2d = GeometryAsset {
        id: 1,
        name: "Determinism2D".into(),
        dim: GeomDim::D2,
        plane: Plane::default(),
        features: vec![
            GeomFeature {
                id: 1,
                name: "Outer".into(),
                enabled: true,
                op: BoolOpOrMod::Union,
                region: Some("outer".into()),
                shape: GeomOp::Rect {
                    center: v2_num([0.0, 0.0]),
                    size: v2_num([0.6, 0.6]),
                    angle_deg: ParamNum::Num(0.0),
                },
            },
            GeomFeature {
                id: 2,
                name: "Core".into(),
                enabled: true,
                op: BoolOpOrMod::Union,
                region: Some("core".into()),
                shape: GeomOp::Circle { center: v2_num([0.0, 0.0]), radius: ParamNum::Num(0.15) },
            },
        ],
        regions: vec![
            RegionTag { name: "outer".into(), color: None, note: String::new() },
            RegionTag { name: "core".into(), color: None, note: String::new() },
        ],
        interfaces: Vec::new(),
        mesh_spec: Some(MeshSpec {
            enabled: true,
            shape: ElemShape::Tri3,
            preset: None,
            size: 0.04,
            min_size: 0.02,
            growth: 1.4,
            auto_refine: true,
            crease_angle: DEFAULT_CREASE_ANGLE,
            ext: Default::default(),
            backend: Default::default(),
        }),
        node_overrides: Vec::new(),
        next_feature_id: 2,
        cad_link: None,
        cad_source: None,
        persistent_face_names: Vec::new(),
        external_script: None,
    };

    let spec_2d = asset_2d.effective_mesh_spec();
    invalidate_mesh_cache(&asset_2d, &spec_2d, &env, None);
    let m2_a = mesh_asset(&asset_2d, &env).unwrap();
    invalidate_mesh_cache(&asset_2d, &spec_2d, &env, None);
    let m2_b = mesh_asset(&asset_2d, &env).unwrap();

    assert_eq!(mesh_topology_hash(&m2_a), mesh_topology_hash(&m2_b), "2D Tri3 topology hash mismatch");
    assert_eq!(m2_a.elems, m2_b.elems, "2D Tri3 elements differ");
    assert_eq!(m2_a.elem_region, m2_b.elem_region, "2D Tri3 elem_region differs");
    assert_eq!(m2_a.nodes, m2_b.nodes, "2D Tri3 nodes differ");

    // 2. Direct uncached mesh_multiregion_2d (Quad4)
    let r_out = Region::new(&[Feature {
        op: BoolOp::Union,
        shape: Shape::Rect { center: [0.0, 0.0], size: [0.6, 0.6], angle: 0.0 },
    }])
    .unwrap();
    let r_core =
        Region::new(&[Feature { op: BoolOp::Union, shape: Shape::Circle { center: [0.0, 0.0], r: 0.15 } }]).unwrap();
    let mp_2d = MeshParams { shape: ElemShape::Quad4, size: 0.05, min_size: 0.025, growth: 1.4 };
    let mq_a = mesh_multiregion_2d(&[(0, r_out.clone()), (1, r_core.clone())], &mp_2d, None).unwrap();
    let mq_b = mesh_multiregion_2d(&[(0, r_out), (1, r_core)], &mp_2d, None).unwrap();
    assert_eq!(mesh_topology_hash(&mq_a), mesh_topology_hash(&mq_b), "2D Quad4 topology hash mismatch");
    assert_eq!(mq_a.elems, mq_b.elems);
    assert_eq!(mq_a.elem_region, mq_b.elem_region);

    // 3. Multi-region 3D GeometryAsset (outer box + inner sphere) meshed twice via mesh_asset
    let asset_3d = GeometryAsset {
        id: 2,
        name: "Determinism3D".into(),
        dim: GeomDim::D3,
        plane: Plane::default(),
        features: vec![
            GeomFeature {
                id: 1,
                name: "Outer".into(),
                enabled: true,
                op: BoolOpOrMod::Union,
                region: Some("outer".into()),
                shape: GeomOp::Box {
                    center: v3_num([0.0; 3]),
                    size: v3_num([0.4, 0.4, 0.4]),
                    rot_deg: v3_num([0.0; 3]),
                },
            },
            GeomFeature {
                id: 2,
                name: "Core".into(),
                enabled: true,
                op: BoolOpOrMod::Union,
                region: Some("core".into()),
                shape: GeomOp::Sphere { center: v3_num([0.0; 3]), radius: ParamNum::Num(0.1) },
            },
        ],
        regions: vec![
            RegionTag { name: "outer".into(), color: None, note: String::new() },
            RegionTag { name: "core".into(), color: None, note: String::new() },
        ],
        interfaces: Vec::new(),
        mesh_spec: Some(MeshSpec {
            enabled: true,
            shape: ElemShape::Tet4,
            preset: None,
            size: 0.045,
            min_size: 0.025,
            growth: 1.4,
            auto_refine: true,
            crease_angle: DEFAULT_CREASE_ANGLE,
            ext: Default::default(),
            backend: Default::default(),
        }),
        node_overrides: Vec::new(),
        next_feature_id: 2,
        cad_link: None,
        cad_source: None,
        persistent_face_names: Vec::new(),
        external_script: None,
    };

    let spec_3d = asset_3d.effective_mesh_spec();
    invalidate_mesh_cache(&asset_3d, &spec_3d, &env, None);
    let m3_a = mesh_asset(&asset_3d, &env).unwrap();
    invalidate_mesh_cache(&asset_3d, &spec_3d, &env, None);
    let m3_b = mesh_asset(&asset_3d, &env).unwrap();

    assert_eq!(mesh_topology_hash(&m3_a), mesh_topology_hash(&m3_b), "3D Tet4 topology hash mismatch");
    assert_eq!(m3_a.elems, m3_b.elems, "3D Tet4 elements differ");
    assert_eq!(m3_a.elem_region, m3_b.elem_region, "3D Tet4 elem_region differs");
    assert_eq!(m3_a.nodes, m3_b.nodes, "3D Tet4 nodes differ");

    // 4. Direct uncached mesh_multiregion_3d (Tet4)
    let s_out = Solid::new(&[Feature {
        op: BoolOp::Union,
        shape: Shape::Box { center: [0.0; 3], size: [0.4, 0.4, 0.4], rot: [0.0; 3] },
    }])
    .unwrap();
    let s_core =
        Solid::new(&[Feature { op: BoolOp::Union, shape: Shape::Sphere { center: [0.0; 3], r: 0.1 } }]).unwrap();
    let mp_3d = MeshParams { shape: ElemShape::Tet4, size: 0.05, min_size: 0.03, growth: 1.4 };
    let ms_a = mesh_multiregion_3d(&[(0, s_out.clone()), (1, s_core.clone())], &mp_3d, None).unwrap();
    let ms_b = mesh_multiregion_3d(&[(0, s_out), (1, s_core)], &mp_3d, None).unwrap();
    assert_eq!(mesh_topology_hash(&ms_a), mesh_topology_hash(&ms_b), "direct 3D Tet4 topology hash mismatch");
    assert_eq!(ms_a.elems, ms_b.elems);
    assert_eq!(ms_a.elem_region, ms_b.elem_region);
}
