//! Interface selector persistence across remeshing, element orders, project persistence,
//! synchronization, renaming, pruning, and multi-region selectors:
//! 1. Step 1 `Plane`, `CadFace`, `Tangent`, and `TangentEdge` interfaces on a 3D box
//!    `[0, 0.4] x [0, 0.3] x [0, 0.3]` resolved via `mesh_asset_with_spec` + `resolve_interfaces`
//!    across `size = 0.05, 0.025` and `Tet4 -> Tet10 -> Hex8`, asserting exact facet areas
//!    (`0.09 m^2` for x-faces, `0.12 m^2` for z-face), node counts, and edge lengths (`0.4 m`).
//! 2. Multi-region `Region` (asserting outward facet normals on higher-ID core region!),
//!    `Plane`, and `Box` (including `surface_only = false` interior nodes in both 3D and 2D)
//!    selectors.
//! 3. Project JSON save/load round-trip, `sync_geometries`, `rename_interface` / `rename_region` /
//!    `rename_feature` preservation, and `prune_dangling_geom_connections`.

use crate::common::*;
use omp::fe::geom::{add, cross, dot, norm, sub};
use omp::fe::select::DEFAULT_CREASE_ANGLE;
use omp::fe::{BFace, Mesh, Plane};
use omp::geom::eval::{empty_env, eval_preview};
use omp::geom::mesh::{mesh_asset, mesh_asset_with_spec, resolve_interfaces};
use omp::geom::sync::{
    prune_dangling_geom_connections, rename_feature, rename_interface, rename_region,
    sync_geometries,
};
use omp::geom::{
    BoolOpOrMod, ExtrudeTarget, GeomDim, GeomEntityKind, GeomFeature, GeomInterfaceDef, GeomOp,
    GeomSelector, GeometryAsset, MeshSpec, NodeOverride, RegionTag, v2_num, v3_num,
};
use omp::library::Domain;

fn facet_area(mesh: &Mesh, f: &BFace) -> f64 {
    let nc = mesh.facet_corners();
    if nc == 3 {
        let (a, b, c) = (
            mesh.nodes[f.nodes[0] as usize],
            mesh.nodes[f.nodes[1] as usize],
            mesh.nodes[f.nodes[2] as usize],
        );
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

fn facet_outward_normal(mesh: &Mesh, f: &BFace) -> [f64; 3] {
    let nc = mesh.facet_corners();
    if nc == 3 {
        let (a, b, c) = (
            mesh.nodes[f.nodes[0] as usize],
            mesh.nodes[f.nodes[1] as usize],
            mesh.nodes[f.nodes[2] as usize],
        );
        cross(sub(b, a), sub(c, a))
    } else {
        let (p0, p1, p2, p3) = (
            mesh.nodes[f.nodes[0] as usize],
            mesh.nodes[f.nodes[1] as usize],
            mesh.nodes[f.nodes[2] as usize],
            mesh.nodes[f.nodes[3] as usize],
        );
        cross(sub(p2, p0), sub(p3, p1))
    }
}

fn facet_centroid(mesh: &Mesh, f: &BFace) -> [f64; 3] {
    let nc = mesh.facet_corners();
    let sum = f.nodes[..nc]
        .iter()
        .fold([0.0; 3], |acc, &nid| add(acc, mesh.nodes[nid as usize]));
    [sum[0] / nc as f64, sum[1] / nc as f64, sum[2] / nc as f64]
}

#[test]
fn geom_interface_persistence() {
    let env = empty_env();
    let mut asset = GeometryAsset {
        id: 1,
        name: "Block".into(),
        dim: GeomDim::D3,
        plane: Plane::default(),
        features: vec![GeomFeature {
            id: 1,
            name: "Box".into(),
            enabled: true,
            op: BoolOpOrMod::Union,
            region: None,
            shape: GeomOp::Box {
                center: v3_num([0.2, 0.15, 0.15]),
                size: v3_num([0.4, 0.3, 0.3]),
                rot_deg: v3_num([0.0; 3]),
            },
        }],
        regions: Vec::new(),
        interfaces: Vec::new(),
        mesh_spec: None,
        node_overrides: Vec::new(),
        next_feature_id: 0,
        cad_link: None,
        external_script: None,
    };

    // Step 1 preview to discover persistent B-rep/patch face ID for the x = 0.4 face
    let prev = eval_preview(&asset, &env, None).unwrap();
    let x1_face = prev
        .tris
        .iter()
        .zip(&prev.face_ids)
        .find_map(|(t, &fid)| {
            t.iter()
                .all(|&vi| (prev.verts[vi as usize][0] - 0.4).abs() < 1e-4)
                .then_some(fid)
        })
        .expect("x = 0.4 face in preview");

    asset.interfaces = vec![
        GeomInterfaceDef {
            name: "plane_x0".into(),
            entity_kind: GeomEntityKind::Face,
            selectors: vec![GeomSelector::Plane {
                point: [0.0, 0.15, 0.15],
                normal: [1.0, 0.0, 0.0],
                tol: 1e-4,
            }],
            surface_only: true,
            frame_axis: None,
            default_domain: Some(Domain::Mech),
        },
        GeomInterfaceDef {
            name: "cad_x1".into(),
            entity_kind: GeomEntityKind::Face,
            selectors: vec![GeomSelector::CadFace {
                feature: 0,
                face: x1_face,
            }],
            surface_only: true,
            frame_axis: None,
            default_domain: Some(Domain::Mech),
        },
        GeomInterfaceDef {
            name: "tangent_z1".into(),
            entity_kind: GeomEntityKind::Face,
            selectors: vec![GeomSelector::Tangent {
                seed: [0.2, 0.15, 0.3],
                angle_deg: 20.0,
            }],
            surface_only: true,
            frame_axis: None,
            default_domain: Some(Domain::Mech),
        },
        GeomInterfaceDef {
            name: "edge_y0_z1".into(),
            entity_kind: GeomEntityKind::Line,
            selectors: vec![GeomSelector::TangentEdge {
                seed: [0.2, 0.0, 0.3],
                angle_deg: 20.0,
                crease: DEFAULT_CREASE_ANGLE,
            }],
            surface_only: true,
            frame_axis: None,
            default_domain: Some(Domain::Mech),
        },
    ];

    let tol = 1e-3;
    for size in [0.05, 0.025] {
        for shape in [ElemShape::Tet4, ElemShape::Tet10, ElemShape::Hex8] {
            let spec = MeshSpec {
                enabled: true,
                shape,
                preset: None,
                size,
                min_size: size,
                growth: 1.4,
                auto_refine: true,
                crease_angle: DEFAULT_CREASE_ANGLE,
                ext: Default::default(),
            };
            asset.mesh_spec = Some(spec.clone());
            let mesh = mesh_asset_with_spec(&asset, &spec, &env, None, None).unwrap();
            let rb_facets = mesh.region_boundary_facets();
            let resolved = resolve_interfaces(&mesh, &asset, Some(&prev)).unwrap();
            assert_eq!(resolved.len(), 4);

            let by_name = |name: &str| {
                resolved
                    .iter()
                    .find(|r| r.name == name)
                    .unwrap_or_else(|| panic!("missing interface {name}"))
            };

            let min_face_nodes = ((0.3 / size).floor() as usize).pow(2);
            let min_edge_nodes = (0.4 / size).floor() as usize + 1;

            let r_plane = by_name("plane_x0");
            let area_plane: f64 = r_plane.facets.iter().map(|&fi| facet_area(&mesh, &rb_facets[fi])).sum();
            assert!(rel(area_plane, 0.09) < 1e-6, "{shape:?} size={size}: plane_x0 area {area_plane} vs 0.09");
            assert!(r_plane.nodes.len() >= min_face_nodes, "{shape:?} size={size}: plane_x0 nodes {}", r_plane.nodes.len());
            for &nid in &r_plane.nodes {
                let p = mesh.nodes[nid as usize];
                assert!(p[0].abs() <= tol, "{shape:?} size={size}: plane_x0 node {p:?} off x=0");
            }

            let r_cad = by_name("cad_x1");
            let area_cad: f64 = r_cad.facets.iter().map(|&fi| facet_area(&mesh, &rb_facets[fi])).sum();
            assert!(rel(area_cad, 0.09) < 1e-6, "{shape:?} size={size}: cad_x1 area {area_cad} vs 0.09");
            assert!(r_cad.nodes.len() >= min_face_nodes, "{shape:?} size={size}: cad_x1 nodes {}", r_cad.nodes.len());
            for &nid in &r_cad.nodes {
                let p = mesh.nodes[nid as usize];
                assert!(
                    (p[0] - 0.4).abs() <= tol,
                    "{shape:?} size={size}: cad_x1 node {p:?} off x=0.4"
                );
            }

            let r_tan = by_name("tangent_z1");
            let area_tan: f64 = r_tan.facets.iter().map(|&fi| facet_area(&mesh, &rb_facets[fi])).sum();
            assert!(rel(area_tan, 0.12) < 1e-6, "{shape:?} size={size}: tangent_z1 area {area_tan} vs 0.12");
            assert!(r_tan.nodes.len() >= min_face_nodes, "{shape:?} size={size}: tangent_z1 nodes {}", r_tan.nodes.len());
            for &nid in &r_tan.nodes {
                let p = mesh.nodes[nid as usize];
                assert!(
                    (p[2] - 0.3).abs() <= tol,
                    "{shape:?} size={size}: tangent_z1 node {p:?} off z=0.3"
                );
            }

            let r_edge = by_name("edge_y0_z1");
            assert!(r_edge.nodes.len() >= min_edge_nodes, "{shape:?} size={size}: edge_y0_z1 nodes {}", r_edge.nodes.len());
            let (mut x_min, mut x_max) = (f64::INFINITY, f64::NEG_INFINITY);
            for &nid in &r_edge.nodes {
                let p = mesh.nodes[nid as usize];
                x_min = x_min.min(p[0]);
                x_max = x_max.max(p[0]);
                assert!(
                    p[1].abs() <= tol && (p[2] - 0.3).abs() <= tol,
                    "{shape:?} size={size}: edge_y0_z1 node {p:?} off edge (y=0, z=0.3)"
                );
            }
            assert!((x_max - x_min - 0.4).abs() <= tol, "{shape:?} size={size}: edge span {} vs 0.4", x_max - x_min);

            for r in &resolved {
                assert!(
                    r.unmapped_overrides.is_empty(),
                    "{shape:?} size={size} {}: unexpected unmapped {:?}",
                    r.name,
                    r.unmapped_overrides
                );
            }
        }
    }
}

#[test]
fn geom_interface_multiregion_selectors() {
    let env = empty_env();

    // 3D 2-region compound: outer [-0.2, 0.2]^3 (region 0), core [-0.08, 0.08]^3 (region 1)
    let asset_3d = GeometryAsset {
        id: 1,
        name: "MultiReg3D".into(),
        dim: GeomDim::D3,
        plane: Plane::default(),
        features: vec![
            GeomFeature {
                id: 1,
                name: "OuterBox".into(),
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
                name: "CoreBox".into(),
                enabled: true,
                op: BoolOpOrMod::Union,
                region: Some("core".into()),
                shape: GeomOp::Box {
                    center: v3_num([0.0; 3]),
                    size: v3_num([0.16, 0.16, 0.16]),
                    rot_deg: v3_num([0.0; 3]),
                },
            },
        ],
        regions: vec![
            RegionTag { name: "outer".into(), color: None, note: String::new() },
            RegionTag { name: "core".into(), color: None, note: String::new() },
        ],
        interfaces: vec![
            GeomInterfaceDef {
                name: "core_boundary".into(),
                entity_kind: GeomEntityKind::Face,
                selectors: vec![GeomSelector::Region { name: "core".into() }],
                surface_only: true,
                frame_axis: None,
                default_domain: Some(Domain::Mech),
            },
            GeomInterfaceDef {
                name: "core_plane_x_pos".into(),
                entity_kind: GeomEntityKind::Face,
                selectors: vec![GeomSelector::Plane {
                    point: [0.08, 0.0, 0.0],
                    normal: [1.0, 0.0, 0.0],
                    tol: 1e-4,
                }],
                surface_only: true,
                frame_axis: None,
                default_domain: Some(Domain::Mech),
            },
            GeomInterfaceDef {
                name: "core_box_vol".into(),
                entity_kind: GeomEntityKind::Volume,
                selectors: vec![GeomSelector::Box {
                    min: [-0.081, -0.081, -0.081],
                    max: [0.081, 0.081, 0.081],
                }],
                surface_only: false,
                frame_axis: None,
                default_domain: Some(Domain::Mech),
            },
        ],
        mesh_spec: Some(MeshSpec {
            enabled: true,
            shape: ElemShape::Hex8,
            preset: None,
            size: 0.04,
            min_size: 0.04,
            growth: 1.3,
            auto_refine: true,
            crease_angle: DEFAULT_CREASE_ANGLE,
            ext: Default::default(),
        }),
        node_overrides: Vec::new(),
        next_feature_id: 0,
        cad_link: None,
        external_script: None,
    };

    let m3 = mesh_asset(&asset_3d, &env).unwrap();
    let rb3 = m3.region_boundary_facets();
    let res3 = resolve_interfaces(&m3, &asset_3d, None).unwrap();

    // Region selector on higher-ID "core" (region 1): area = 6 * 0.16^2 = 0.1536 m^2,
    // and EVERY facet must belong to region 1 with OUTWARD normal (dot(normal, centroid) > 0).
    let r_core = res3.iter().find(|r| r.name == "core_boundary").unwrap();
    let core_area: f64 = r_core.facets.iter().map(|&fi| facet_area(&m3, &rb3[fi])).sum();
    assert!(rel(core_area, 6.0 * 0.16 * 0.16) < 1e-6, "core_boundary area {core_area}");
    assert_eq!(r_core.nodes.len(), 5 * 5 * 5 - 3 * 3 * 3, "expected 98 boundary nodes on 4x4x4 core surface");
    for &fi in &r_core.facets {
        let bf = &rb3[fi];
        assert_eq!(m3.elem_region_of(bf.elem as usize), 1, "facet elem must belong to core region 1");
        let n = facet_outward_normal(&m3, bf);
        let c = facet_centroid(&m3, bf);
        assert!(dot(n, c) > 0.0, "core facet normal {n:?} at {c:?} points inward instead of outward");
    }

    // Plane selector on x = 0.08 internal interface: area = 0.16 * 0.16 = 0.0256 m^2
    let r_plane = res3.iter().find(|r| r.name == "core_plane_x_pos").unwrap();
    let plane_area: f64 = r_plane.facets.iter().map(|&fi| facet_area(&m3, &rb3[fi])).sum();
    assert!(rel(plane_area, 0.16 * 0.16) < 1e-6, "core_plane_x_pos area {plane_area}");
    assert_eq!(r_plane.nodes.len(), 25);

    // Box selector with surface_only = false must include strictly interior nodes (e.g. [0,0,0])
    let r_vol = res3.iter().find(|r| r.name == "core_box_vol").unwrap();
    assert_eq!(r_vol.nodes.len(), 5 * 5 * 5, "surface_only=false must include all 125 interior+boundary nodes");
    let has_origin = r_vol.nodes.iter().any(|&nid| norm(m3.nodes[nid as usize]) < 1e-9);
    assert!(has_origin, "core_box_vol missing strictly interior node at origin");

    // 2D multi-region Box selector with surface_only = false must include interior nodes
    let asset_2d = GeometryAsset {
        id: 2,
        name: "MultiReg2D".into(),
        dim: GeomDim::D2,
        plane: Plane::default(),
        features: vec![
            GeomFeature {
                id: 1,
                name: "OuterRect".into(),
                enabled: true,
                op: BoolOpOrMod::Union,
                region: Some("outer".into()),
                shape: GeomOp::Rect {
                    center: v2_num([0.0, 0.0]),
                    size: v2_num([0.4, 0.4]),
                    angle_deg: omp::geom::ParamNum::Num(0.0),
                },
            },
            GeomFeature {
                id: 2,
                name: "CoreCircle".into(),
                enabled: true,
                op: BoolOpOrMod::Union,
                region: Some("core".into()),
                shape: GeomOp::Circle {
                    center: v2_num([0.0, 0.0]),
                    radius: omp::geom::ParamNum::Num(0.12),
                },
            },
        ],
        regions: vec![
            RegionTag { name: "outer".into(), color: None, note: String::new() },
            RegionTag { name: "core".into(), color: None, note: String::new() },
        ],
        interfaces: vec![GeomInterfaceDef {
            name: "core_interior_2d".into(),
            entity_kind: GeomEntityKind::Volume,
            selectors: vec![GeomSelector::Box {
                min: [-0.13, -0.13, -0.01],
                max: [0.13, 0.13, 0.01],
            }],
            surface_only: false,
            frame_axis: None,
            default_domain: Some(Domain::Mech),
        }],
        mesh_spec: Some(MeshSpec {
            enabled: true,
            shape: ElemShape::Tri3,
            preset: None,
            size: 0.03,
            min_size: 0.03,
            growth: 1.3,
            auto_refine: true,
            crease_angle: DEFAULT_CREASE_ANGLE,
            ext: Default::default(),
        }),
        node_overrides: Vec::new(),
        next_feature_id: 0,
        cad_link: None,
        external_script: None,
    };
    let m2 = mesh_asset(&asset_2d, &env).unwrap();
    let res2 = resolve_interfaces(&m2, &asset_2d, None).unwrap();
    let r2_box = &res2[0];
    let interior_count = r2_box
        .nodes
        .iter()
        .filter(|&&nid| {
            let p = m2.nodes[nid as usize];
            (p[0] * p[0] + p[1] * p[1]).sqrt() < 0.09
        })
        .count();
    assert!(interior_count > 3, "2D multi-region Box selector (surface_only=false) lost interior nodes: count={interior_count}");
}

#[test]
fn geom_interface_sync_rename_prune_and_project_roundtrip() {
    let mut bld = B::new("PersistProj", "");

    // Profile 2D asset (id = 1) with region + named feature + Region selector interface
    let prof_asset = GeometryAsset {
        id: 1,
        name: "Profile2D".into(),
        dim: GeomDim::D2,
        plane: Plane::default(),
        features: vec![GeomFeature {
            id: 1,
            name: "ProfRect".into(),
            enabled: true,
            op: BoolOpOrMod::Union,
            region: Some("inner_reg".into()),
            shape: GeomOp::Rect {
                center: v2_num([0.0, 0.0]),
                size: v2_num([0.2, 0.2]),
                angle_deg: omp::geom::ParamNum::Num(0.0),
            },
        }],
        regions: vec![RegionTag { name: "inner_reg".into(), color: None, note: String::new() }],
        interfaces: vec![GeomInterfaceDef {
            name: "reg_iface".into(),
            entity_kind: GeomEntityKind::Line,
            selectors: vec![GeomSelector::Region { name: "inner_reg".into() }],
            surface_only: true,
            frame_axis: None,
            default_domain: Some(Domain::Mech),
        }],
        mesh_spec: None,
        node_overrides: Vec::new(),
        next_feature_id: 1,
        cad_link: None,
        external_script: None,
    };

    let solid_id = bld.add("fe_solid", "SolidPart", 200.0, 100.0, &[]);
    let shell_id = bld.add("fe_shell", "ShellPart", 200.0, 250.0, &[]);
    let fix_id = bld.add("fixed_support", "Fix", 50.0, 100.0, &[]);
    let force_id = bld.add("force", "Load", 350.0, 100.0, &[]);

    let mut p = bld.p;
    let prof_aid = p.add_geometry(prof_asset);

    // 3D solid asset referencing Profile2D + two Plane interfaces + NodeOverride
    let solid_asset = GeometryAsset {
        id: 2,
        name: "ExtrudedSolid".into(),
        dim: GeomDim::D3,
        plane: Plane::default(),
        features: vec![GeomFeature {
            id: 1,
            name: "Extrude".into(),
            enabled: true,
            op: BoolOpOrMod::Union,
            region: None,
            shape: GeomOp::Extrude2D {
                profile: Box::new(ExtrudeTarget::Profile {
                    asset_id: prof_aid,
                    profile: Some("ProfRect".into()),
                }),
                origin: v3_num([0.0; 3]),
                rot_deg: v3_num([0.0; 3]),
                dir: v3_num([0.0, 0.0, 0.4]),
            },
        }],
        regions: Vec::new(),
        interfaces: vec![
            GeomInterfaceDef {
                name: "left".into(),
                entity_kind: GeomEntityKind::Face,
                selectors: vec![GeomSelector::Plane {
                    point: [-0.1, 0.0, 0.2],
                    normal: [1.0, 0.0, 0.0],
                    tol: 1e-4,
                }],
                surface_only: true,
                frame_axis: None,
                default_domain: Some(Domain::Mech),
            },
            GeomInterfaceDef {
                name: "top".into(),
                entity_kind: GeomEntityKind::Face,
                selectors: vec![GeomSelector::Plane {
                    point: [0.0, 0.0, 0.4],
                    normal: [0.0, 0.0, 1.0],
                    tol: 1e-4,
                }],
                surface_only: true,
                frame_axis: None,
                default_domain: Some(Domain::Mech),
            },
        ],
        mesh_spec: None,
        node_overrides: vec![NodeOverride {
            interface_name: "left".into(),
            topology_hash: Some(42),
            add_nodes: vec![0],
            remove_nodes: Vec::new(),
            add_positions: vec![[-0.1, 0.0, 0.2]],
            remove_positions: Vec::new(),
        }],
        next_feature_id: 1,
        cad_link: None,
        external_script: None,
    };

    let solid_aid = p.add_geometry(solid_asset);
    p.bind_geometry(solid_id, solid_aid, None, None);
    p.bind_geometry(shell_id, prof_aid, Some("inner_reg".into()), Some("ProfRect".into()));
    sync_geometries(&mut p);

    p.connect((fix_id, "to"), (solid_id, "left"));
    p.connect((force_id, "to"), (solid_id, "top"));
    p.comp_mut(solid_id).unwrap().interface_places.insert("left".into(), omp::model::InterfacePlace { side: omp::library::Side::Left, order: 0.0 });

    // Project JSON save/load round-trip + sync_geometries preserves bindings and connections
    let json = serde_json::to_string(&p).unwrap();
    let mut loaded: Project = serde_json::from_str(&json).unwrap();
    assert_eq!(loaded, p);
    sync_geometries(&mut loaded);
    assert_eq!(loaded.connections.len(), 2);

    // Rename interface "left" -> "left_renamed": rewrites asset, override, GeomRef, interface_places, and connections
    rename_interface(&mut loaded, solid_aid, "left", "left_renamed");
    assert_eq!(prune_dangling_geom_connections(&mut loaded), 0);
    assert!(loaded.geometry(solid_aid).unwrap().interfaces.iter().any(|i| i.name == "left_renamed"));
    assert_eq!(loaded.geometry(solid_aid).unwrap().node_overrides[0].interface_name, "left_renamed");
    assert!(loaded.comp(solid_id).unwrap().interface_places.contains_key("left_renamed"));
    assert!(loaded.connections.iter().any(|cn| cn.b.comp == solid_id && cn.b.interface == "left_renamed"));

    // Rename region "inner_reg" -> "core_reg": rewrites asset regions, features, Region selector, and GeomRef.region
    rename_region(&mut loaded, prof_aid, "inner_reg", "core_reg");
    let prof = loaded.geometry(prof_aid).unwrap();
    assert_eq!(prof.regions[0].name, "core_reg");
    assert_eq!(prof.features[0].region.as_deref(), Some("core_reg"));
    assert_eq!(prof.interfaces[0].selectors[0], GeomSelector::Region { name: "core_reg".into() });
    assert_eq!(loaded.comp(shell_id).unwrap().geom.as_ref().unwrap().region.as_deref(), Some("core_reg"));

    // Rename feature "ProfRect" -> "ProfRectNew": rewrites feature name, ExtrudeTarget.profile, and GeomRef.profile
    rename_feature(&mut loaded, prof_aid, "ProfRect", "ProfRectNew");
    assert_eq!(loaded.geometry(prof_aid).unwrap().features[0].name, "ProfRectNew");
    assert_eq!(loaded.comp(shell_id).unwrap().geom.as_ref().unwrap().profile.as_deref(), Some("ProfRectNew"));
    match &loaded.geometry(solid_aid).unwrap().features[0].shape {
        GeomOp::Extrude2D { profile, .. } => match profile.as_ref() {
            ExtrudeTarget::Profile { profile, .. } => assert_eq!(profile.as_deref(), Some("ProfRectNew")),
            _ => panic!("expected Profile"),
        },
        _ => panic!("expected Extrude2D"),
    }

    // Remove interface "top" and confirm prune_dangling_geom_connections removes its dangling wire (1)
    loaded.geometry_mut(solid_aid).unwrap().interfaces.retain(|i| i.name != "top");
    let pruned = prune_dangling_geom_connections(&mut loaded);
    assert_eq!(pruned, 1, "expected 1 pruned connection for removed 'top' interface");
    assert_eq!(loaded.connections.len(), 1);
    assert_eq!(loaded.connections[0].b.interface, "left_renamed");
}
