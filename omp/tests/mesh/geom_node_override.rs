//! Node-level interface override persistence across remeshing:
//! `record_node_override` records both exact node IDs (and `mesh_topology_hash`) and 3D spatial
//! coordinates. On identical topology, exact IDs apply; when topology changes, `resolve_interfaces`
//! re-snaps added and removed positions to the nearest mesh nodes within `0.25 * mesh.mean_edge()`
//! (handling face-interior positions, `MeshPreset` active sizing across scales, and multi-region
//! boundary/interface facets), and flags out-of-tolerance positions in `unmapped_overrides`.

use crate::common::*;
use omp::fe::Plane;
use omp::fe::geom::{dist, dot};
use omp::fe::select::DEFAULT_CREASE_ANGLE;
use omp::geom::eval::{empty_env, eval_preview};
use omp::geom::mesh::{mesh_asset, mesh_topology_hash, record_node_override, resolve_interfaces};
use omp::geom::{
    BoolOpOrMod, GeomDim, GeomEntityKind, GeomFeature, GeomInterfaceDef, GeomOp, GeomSelector, GeometryAsset,
    MeshPreset, MeshSpec, NodeOverride, RegionTag, v3_num,
};
use omp::library::Domain;

fn nearest_node(nodes: &[[f64; 3]], target: [f64; 3]) -> (u32, f64) {
    nodes
        .iter()
        .enumerate()
        .map(|(i, &p)| (i as u32, dist(p, target)))
        .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
        .unwrap()
}

fn is_box_corner(p: [f64; 3], lo: [f64; 3], hi: [f64; 3]) -> bool {
    (0..3).all(|k| (p[k] - lo[k]).abs() < 1e-4 || (p[k] - hi[k]).abs() < 1e-4)
}

#[test]
fn geom_node_override() {
    let env = empty_env();
    let mut asset = GeometryAsset {
        id: 1,
        name: "OverrideBox".into(),
        dim: GeomDim::D3,
        plane: Plane::default(),
        features: vec![GeomFeature {
            id: 1,
            name: "Box".into(),
            enabled: true,
            op: BoolOpOrMod::Union,
            region: None,
            shape: GeomOp::Box {
                center: v3_num([0.2, 0.1, 0.1]),
                size: v3_num([0.4, 0.2, 0.2]),
                rot_deg: v3_num([0.0; 3]),
            },
        }],
        regions: Vec::new(),
        interfaces: vec![GeomInterfaceDef {
            name: "left".into(),
            entity_kind: GeomEntityKind::Face,
            selectors: vec![GeomSelector::Plane { point: [0.0, 0.1, 0.1], normal: [1.0, 0.0, 0.0], tol: 1e-4 }],
            surface_only: true,
            frame_axis: None,
            default_domain: Some(Domain::Mech),
        }],
        mesh_spec: Some(MeshSpec {
            enabled: true,
            shape: ElemShape::Tet4,
            preset: None,
            size: 0.05,
            min_size: 0.05,
            growth: 1.4,
            auto_refine: true,
            crease_angle: DEFAULT_CREASE_ANGLE,
            ext: Default::default(),
            backend: Default::default(),
        }),
        node_overrides: Vec::new(),
        next_feature_id: 0,
        cad_link: None,
        cad_source: None,
        persistent_face_names: Vec::new(),
        external_script: None,
    };

    let prev = eval_preview(&asset, &env, None).unwrap();
    let m1 = mesh_asset(&asset, &env).unwrap();

    // Pick face-interior nodes (strictly off box corners) on x=0.4 and x=0.0
    let add_pt = [0.4, 0.1, 0.1];
    let rm_pt = [0.0, 0.1, 0.1];
    let (add_nid, _) = nearest_node(&m1.nodes, add_pt);
    let (rm_nid, _) = nearest_node(&m1.nodes, rm_pt);
    assert!(
        !is_box_corner(m1.nodes[add_nid as usize], [0.0; 3], [0.4, 0.2, 0.2]),
        "add node {:?} must be face-interior, not a corner",
        m1.nodes[add_nid as usize]
    );
    assert!(
        !is_box_corner(m1.nodes[rm_nid as usize], [0.0; 3], [0.4, 0.2, 0.2]),
        "remove node {:?} must be face-interior, not a corner",
        m1.nodes[rm_nid as usize]
    );

    let ov = record_node_override(&m1, "left", vec![add_nid], vec![rm_nid]);
    assert_eq!(ov.topology_hash, Some(mesh_topology_hash(&m1)));
    asset.node_overrides.push(ov);

    // 1. Same topology: exact node ID overrides apply
    let r1 = resolve_interfaces(&m1, &asset, Some(&prev)).unwrap();
    let left1 = &r1[0];
    assert!(left1.unmapped_overrides.is_empty(), "unmapped on m1: {:?}", left1.unmapped_overrides);
    assert!(!left1.auto_nodes.contains(&add_nid));
    assert!(left1.nodes.contains(&add_nid), "added node missing on m1");
    assert!(left1.auto_nodes.contains(&rm_nid));
    assert!(!left1.nodes.contains(&rm_nid), "removed node still present on m1");

    // 2. Remesh at finer size = 0.025 and perturb override positions by 0.12 * mean_edge
    //    (off exact mesh vertices) to genuinely exercise spatial grid re-snapping
    let new_size = 0.025;
    asset.mesh_spec.as_mut().unwrap().size = new_size;
    asset.mesh_spec.as_mut().unwrap().min_size = new_size;
    let m2 = mesh_asset(&asset, &env).unwrap();
    assert_ne!(mesh_topology_hash(&m2), mesh_topology_hash(&m1), "mesh topology should change");

    let (add_nid2, _) = nearest_node(&m2.nodes, add_pt);
    let (rm_nid2, _) = nearest_node(&m2.nodes, rm_pt);
    assert!(!is_box_corner(m2.nodes[add_nid2 as usize], [0.0; 3], [0.4, 0.2, 0.2]));
    assert!(!is_box_corner(m2.nodes[rm_nid2 as usize], [0.0; 3], [0.4, 0.2, 0.2]));
    let me2 = m2.mean_edge();
    let add_shifted =
        [m2.nodes[add_nid2 as usize][0], m2.nodes[add_nid2 as usize][1] + 0.12 * me2, m2.nodes[add_nid2 as usize][2]];
    let rm_shifted =
        [m2.nodes[rm_nid2 as usize][0], m2.nodes[rm_nid2 as usize][1], m2.nodes[rm_nid2 as usize][2] + 0.12 * me2];
    asset.node_overrides = vec![NodeOverride {
        interface_name: "left".into(),
        topology_hash: Some(mesh_topology_hash(&m1)),
        add_nodes: vec![add_nid],
        remove_nodes: vec![rm_nid],
        add_positions: vec![add_shifted],
        remove_positions: vec![rm_shifted],
    }];

    let r2 = resolve_interfaces(&m2, &asset, Some(&prev)).unwrap();
    let left2 = &r2[0];
    assert!(
        left2.unmapped_overrides.is_empty(),
        "expected zero unmapped overrides after remesh snap, got {:?}",
        left2.unmapped_overrides
    );
    assert!(!left2.auto_nodes.contains(&add_nid2));
    assert!(left2.nodes.contains(&add_nid2), "shifted face-interior add node did not snap");
    assert!(left2.auto_nodes.contains(&rm_nid2));
    assert!(!left2.nodes.contains(&rm_nid2), "shifted face-interior remove node did not snap");

    // 3. Out-of-tolerance off-surface override must be reported in unmapped_overrides
    asset.node_overrides = vec![NodeOverride {
        interface_name: "left".into(),
        topology_hash: Some(0),
        add_nodes: vec![0],
        remove_nodes: Vec::new(),
        add_positions: vec![[0.2, 0.1, 1.0]],
        remove_positions: Vec::new(),
    }];
    let r3 = resolve_interfaces(&m2, &asset, Some(&prev)).unwrap();
    assert!(
        !r3[0].unmapped_overrides.is_empty(),
        "off-surface override beyond 0.25*mean_edge should be flagged as unmapped"
    );
}

#[test]
fn geom_node_override_preset_uses_mean_edge() {
    let env = empty_env();

    // Large 10 m box with Coarse preset while raw MeshSpec.size stays 0.05 m:
    // snap tolerance must use 0.25 * mesh.mean_edge(), NOT 0.25 * 0.05 = 0.0125 m.
    let mut big = GeometryAsset {
        id: 2,
        name: "BigPresetBox".into(),
        dim: GeomDim::D3,
        plane: Plane::default(),
        features: vec![GeomFeature {
            id: 1,
            name: "Box".into(),
            enabled: true,
            op: BoolOpOrMod::Union,
            region: None,
            shape: GeomOp::Box {
                center: v3_num([5.0, 2.5, 2.5]),
                size: v3_num([10.0, 5.0, 5.0]),
                rot_deg: v3_num([0.0; 3]),
            },
        }],
        regions: Vec::new(),
        interfaces: vec![GeomInterfaceDef {
            name: "left".into(),
            entity_kind: GeomEntityKind::Face,
            selectors: vec![GeomSelector::Plane { point: [0.0, 2.5, 2.5], normal: [1.0, 0.0, 0.0], tol: 1e-4 }],
            surface_only: true,
            frame_axis: None,
            default_domain: Some(Domain::Mech),
        }],
        mesh_spec: Some(MeshSpec {
            enabled: true,
            shape: ElemShape::Tet4,
            preset: Some(MeshPreset::Coarse),
            size: 0.05,
            min_size: 0.05,
            growth: 1.4,
            auto_refine: true,
            crease_angle: DEFAULT_CREASE_ANGLE,
            ext: Default::default(),
            backend: Default::default(),
        }),
        node_overrides: Vec::new(),
        next_feature_id: 0,
        cad_link: None,
        cad_source: None,
        persistent_face_names: Vec::new(),
        external_script: None,
    };

    let m_big = mesh_asset(&big, &env).unwrap();
    let me_big = m_big.mean_edge();
    assert!(me_big > 0.2, "expected large preset mean_edge > 0.2 m, got {me_big}");

    let (add_nid, _) = nearest_node(&m_big.nodes, [10.0, 2.5, 2.5]);
    let target = m_big.nodes[add_nid as usize];
    // Shift by 0.12 * mean_edge (> 0.25 * raw size = 0.0125 m, but < 0.25 * mean_edge)
    let shift = 0.12 * me_big;
    assert!(shift > 0.25 * 0.05, "shift {shift} should exceed raw MeshSpec.size tolerance");
    big.node_overrides = vec![NodeOverride {
        interface_name: "left".into(),
        topology_hash: Some(0),
        add_nodes: vec![add_nid],
        remove_nodes: Vec::new(),
        add_positions: vec![[target[0], target[1] + shift, target[2]]],
        remove_positions: Vec::new(),
    }];
    let res_big = resolve_interfaces(&m_big, &big, None).unwrap();
    assert!(
        res_big[0].unmapped_overrides.is_empty(),
        "preset snap should use mean_edge ({me_big}), got unmapped {:?}",
        res_big[0].unmapped_overrides
    );
    assert!(res_big[0].nodes.contains(&add_nid));

    // Small 5 mm box with Fine preset while raw MeshSpec.size stays 0.05 m:
    // an off-surface point 3 mm away (< 0.25 * 0.05 = 12.5 mm) must NOT snap because mean_edge << 5 mm.
    let mut small = GeometryAsset {
        id: 3,
        name: "SmallPresetBox".into(),
        dim: GeomDim::D3,
        plane: Plane::default(),
        features: vec![GeomFeature {
            id: 1,
            name: "Box".into(),
            enabled: true,
            op: BoolOpOrMod::Union,
            region: None,
            shape: GeomOp::Box { center: v3_num([0.0025; 3]), size: v3_num([0.005; 3]), rot_deg: v3_num([0.0; 3]) },
        }],
        regions: Vec::new(),
        interfaces: vec![GeomInterfaceDef {
            name: "left".into(),
            entity_kind: GeomEntityKind::Face,
            selectors: vec![GeomSelector::Plane { point: [0.0, 0.0025, 0.0025], normal: [1.0, 0.0, 0.0], tol: 1e-6 }],
            surface_only: true,
            frame_axis: None,
            default_domain: Some(Domain::Mech),
        }],
        mesh_spec: Some(MeshSpec {
            enabled: true,
            shape: ElemShape::Tet4,
            preset: Some(MeshPreset::Fine),
            size: 0.05,
            min_size: 0.05,
            growth: 1.4,
            auto_refine: true,
            crease_angle: DEFAULT_CREASE_ANGLE,
            ext: Default::default(),
            backend: Default::default(),
        }),
        node_overrides: vec![NodeOverride {
            interface_name: "left".into(),
            topology_hash: Some(0),
            add_nodes: vec![0],
            remove_nodes: Vec::new(),
            add_positions: vec![[0.0025, 0.0025, 0.008]], // 3 mm above top face
            remove_positions: Vec::new(),
        }],
        next_feature_id: 0,
        cad_link: None,
        cad_source: None,
        persistent_face_names: Vec::new(),
        external_script: None,
    };
    let m_small = mesh_asset(&small, &env).unwrap();
    assert!(m_small.mean_edge() < 0.005, "expected small preset mean_edge < 5 mm, got {}", m_small.mean_edge());
    let res_small = resolve_interfaces(&m_small, &small, None).unwrap();
    assert!(
        !res_small[0].unmapped_overrides.is_empty(),
        "small preset must reject 3 mm off-surface override instead of using raw MeshSpec.size=0.05"
    );
    small.node_overrides.clear();
}

#[test]
fn geom_node_override_multiregion() {
    let env = empty_env();
    let mut asset = GeometryAsset {
        id: 4,
        name: "MultiRegOverride".into(),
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
                name: "core_x_pos".into(),
                entity_kind: GeomEntityKind::Face,
                selectors: vec![GeomSelector::Plane { point: [0.08, 0.0, 0.0], normal: [1.0, 0.0, 0.0], tol: 1e-4 }],
                surface_only: true,
                frame_axis: None,
                default_domain: Some(Domain::Mech),
            },
            GeomInterfaceDef {
                name: "core_region".into(),
                entity_kind: GeomEntityKind::Face,
                selectors: vec![GeomSelector::Region { name: "core".into() }],
                surface_only: true,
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
            backend: Default::default(),
        }),
        node_overrides: Vec::new(),
        next_feature_id: 0,
        cad_link: None,
        cad_source: None,
        persistent_face_names: Vec::new(),
        external_script: None,
    };

    let m1 = mesh_asset(&asset, &env).unwrap();
    assert_eq!(m1.regions_present(), vec![0, 1]);

    // Add an internal interface node on x = -0.08 (core-outer interface, y=0, z=0) and remove [0.08, 0.0, 0.0]
    let (add_nid, add_d) = nearest_node(&m1.nodes, [-0.08, 0.0, 0.0]);
    let (rm_nid, rm_d) = nearest_node(&m1.nodes, [0.08, 0.0, 0.0]);
    assert!(add_d < 1e-6 && rm_d < 1e-6);

    let ov = record_node_override(&m1, "core_x_pos", vec![add_nid], vec![rm_nid]);
    asset.node_overrides.push(ov);
    // Also apply a non-trivial override to core_region (remove [0.08, 0, 0])
    let ov_reg = record_node_override(&m1, "core_region", Vec::new(), vec![rm_nid]);
    asset.node_overrides.push(ov_reg);

    let r1 = resolve_interfaces(&m1, &asset, None).unwrap();
    assert!(r1[0].unmapped_overrides.is_empty());
    assert!(r1[0].nodes.contains(&add_nid));
    assert!(!r1[0].nodes.contains(&rm_nid));
    let rb1 = m1.region_boundary_facets();
    assert!(!r1[0].facets.is_empty());
    for &fi in &r1[0].facets {
        assert!(
            dot(m1.facet_area(&rb1[fi]), [1.0, 0.0, 0.0]) > 0.0,
            "m1 core_x_pos facet {fi} normal {:?} must align with +x",
            m1.facet_area(&rb1[fi])
        );
    }
    assert!(!r1[1].facets.is_empty());
    for &fi in &r1[1].facets {
        assert_eq!(
            m1.elem_region_of(rb1[fi].elem as usize),
            1,
            "m1 core_region facet {fi} must belong to core region 1"
        );
    }

    // Refine Hex8 mesh to size = 0.02 and verify multi-region internal interface override re-snaps
    asset.mesh_spec.as_mut().unwrap().size = 0.02;
    asset.mesh_spec.as_mut().unwrap().min_size = 0.02;
    let m2 = mesh_asset(&asset, &env).unwrap();
    let r2 = resolve_interfaces(&m2, &asset, None).unwrap();
    assert!(r2[0].unmapped_overrides.is_empty(), "multiregion unmapped: {:?}", r2[0].unmapped_overrides);
    let (add_nid2, _) = nearest_node(&m2.nodes, [-0.08, 0.0, 0.0]);
    let (rm_nid2, _) = nearest_node(&m2.nodes, [0.08, 0.0, 0.0]);
    assert!(r2[0].nodes.contains(&add_nid2), "internal interface add node lost on remesh");
    assert!(!r2[0].nodes.contains(&rm_nid2), "internal interface remove node not excluded on remesh");
    let rb2 = m2.region_boundary_facets();
    assert!(!r2[0].facets.is_empty());
    for &fi in &r2[0].facets {
        assert!(
            dot(m2.facet_area(&rb2[fi]), [1.0, 0.0, 0.0]) > 0.0,
            "m2 core_x_pos facet {fi} normal {:?} must align with +x",
            m2.facet_area(&rb2[fi])
        );
    }
    assert!(!r2[1].facets.is_empty());
    for &fi in &r2[1].facets {
        assert_eq!(
            m2.elem_region_of(rb2[fi].elem as usize),
            1,
            "m2 core_region facet {fi} must belong to core region 1"
        );
    }
}
