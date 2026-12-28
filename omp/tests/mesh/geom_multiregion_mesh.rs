//! Conforming multi-region 2D & 3D meshing:
//! - 2D compound: square [-0.3, 0.3]^2 (outer, region 0) + concentric disk r = 0.15 (core, region 1),
//!   meshed via `mesh_asset` (Tri3) and `mesh_multiregion_2d` (Quad4).
//!   Analytic areas: A_core = pi * 0.15^2 ≈ 0.0706858 m^2, A_outer = 0.36 - A_core ≈ 0.2893142 m^2.
//! - 3D compound (curved): outer box [-0.2, 0.2]^3 (outer, region 0) + inner sphere r = 0.1 (core, region 1),
//!   meshed via `mesh_asset` (`mesh_multiregion_3d`, Tet4).
//!   Analytic volumes: V_core = 4/3 * pi * 0.1^3 ≈ 0.00418879 m^3, V_outer = 0.064 - V_core ≈ 0.05981121 m^3.
//! - 3D compound (structured hex): outer box [-0.2, 0.2]^3 + inner box [-0.08, 0.08]^3 via
//!   `mesh_multiregion_3d` (Hex8). Analytic volumes: V_core = 0.16^3 = 0.004096 m^3,
//!   V_outer = 0.064 - 0.004096 = 0.059904 m^3.
//!
//! Asserts: `elem_region` covers all regions, zero cracks (every count-1 boundary facet lies on the
//! true outer boundary), zero non-manifold facets (facet incidence count in {1, 2}), and shared
//! interface facets between regions have identical corner node IDs (zero hanging nodes).

use crate::common::*;
use omp::fe::geom::{Region, Solid, add, cross, dot, norm, sub};
use omp::fe::mesh2d::mesh_multiregion_2d;
use omp::fe::mesh3d::mesh_multiregion_3d;
use omp::fe::select::DEFAULT_CREASE_ANGLE;
use omp::fe::{Feature as FeFeature, Mesh, Plane, Shape as FeShape};
use omp::geom::eval::empty_env;
use omp::geom::mesh::{compute_mesh_quality, mesh_asset};
use omp::geom::{
    BoolOpOrMod, GeomDim, GeomFeature, GeomOp, GeometryAsset, MeshSpec, ParamNum, RegionTag, v2_num, v3_num,
};
use std::collections::HashMap;
use std::f64::consts::PI;

fn check_2d_conformity_n(
    label: &str,
    m: &Mesh,
    outer_half: f64,
    exp_areas: &[f64],
    area_rel: f64,
    iface_check: &dyn Fn([f64; 3], u32, u32) -> bool,
) {
    let n_reg = exp_areas.len();
    assert_eq!(m.elem_region.len(), m.elems.len(), "{label}: elem_region len");
    let expected_regs: Vec<u32> = (0..n_reg as u32).collect();
    assert_eq!(m.regions_present(), expected_regs, "{label}: regions_present");

    let qual = compute_mesh_quality(m);
    assert!(
        qual.min_jacobian > 0.0,
        "{label}: expected positive min_jacobian, got {} (warnings: {:?})",
        qual.min_jacobian,
        qual.warnings
    );

    let is_tri = m.shape.linear() == ElemShape::Tri3;
    let mut areas = vec![0.0f64; n_reg];
    let mut sum_signed = 0.0f64;
    let mut sum_abs = 0.0f64;
    for (ei, e) in m.elems.iter().enumerate() {
        let r = m.elem_region_of(ei) as usize;
        let a = if is_tri {
            let (p0, p1, p2) = (m.nodes[e[0] as usize], m.nodes[e[1] as usize], m.nodes[e[2] as usize]);
            0.5 * ((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]))
        } else {
            let (p0, p1, p2, p3) =
                (m.nodes[e[0] as usize], m.nodes[e[1] as usize], m.nodes[e[2] as usize], m.nodes[e[3] as usize]);
            0.5 * ((p2[0] - p0[0]) * (p3[1] - p1[1]) - (p2[1] - p0[1]) * (p3[0] - p1[0]))
        };
        assert!(a > 0.0, "{label}: non-positive 2D element area {a}");
        sum_signed += a;
        sum_abs += a.abs();
        areas[r] += a;
    }
    close(sum_abs, sum_signed, 1e-12 * sum_abs, &format!("{label}: Σ|A| vs ΣA (inverted elements)"));
    for (r, &exp_a) in exp_areas.iter().enumerate() {
        assert_rel_close(areas[r], exp_a, area_rel, &format!("{label}: region {r} area"));
    }
    let exp_total: f64 = exp_areas.iter().sum();
    assert_rel_close(sum_signed, exp_total, 1e-3, &format!("{label}: total area"));

    // Check every element edge for manifoldness, outer boundary cracks, and zero hanging nodes
    let lin = m.shape.linear();
    let faces = lin.faces();
    let mut edge_owners: HashMap<[u32; 2], Vec<u32>> = HashMap::new();
    for (ei, e) in m.elems.iter().enumerate() {
        let reg = m.elem_region_of(ei);
        for f in faces {
            let (u, v) = (e[f[0]], e[f[1]]);
            let key = [u.min(v), u.max(v)];
            edge_owners.entry(key).or_default().push(reg);
        }
    }

    let mut shared_by_pair: HashMap<(u32, u32), usize> = HashMap::new();
    for (key, regs) in &edge_owners {
        assert!(regs.len() == 1 || regs.len() == 2, "{label}: non-manifold edge {key:?} with incidence {}", regs.len());
        if regs.len() == 1 {
            for &nid in key {
                let p = m.nodes[nid as usize];
                let d_out = (p[0].abs().max(p[1].abs()) - outer_half).abs();
                assert!(d_out <= 1e-4, "{label}: interior crack edge node at {p:?}");
            }
        } else if regs[0] != regs[1] {
            let pair = (regs[0].min(regs[1]), regs[0].max(regs[1]));
            *shared_by_pair.entry(pair).or_insert(0) += 1;
            for &nid in key {
                let p = m.nodes[nid as usize];
                assert!(
                    iface_check(p, pair.0, pair.1),
                    "{label}: interface node {p:?} off interface between regions {pair:?}"
                );
            }
        }
    }
    let total_shared: usize = shared_by_pair.values().sum();
    assert!(total_shared > 4, "{label}: expected shared interface edges, got {total_shared}");
    for (&(a, b), &cnt) in &shared_by_pair {
        assert_eq!(m.region_interface_facets(a, b).len(), cnt, "{label}: region_interface_facets({a}, {b}) count");
    }
}

fn check_2d_conformity(
    label: &str,
    m: &Mesh,
    outer_half: f64,
    iface_r: f64,
    iface_tol: f64,
    exp_areas: [f64; 2],
    area_rel: f64,
) {
    check_2d_conformity_n(label, m, outer_half, &exp_areas, area_rel, &|p, _, _| {
        let r = (p[0] * p[0] + p[1] * p[1]).sqrt();
        (r - iface_r).abs() <= iface_tol
    });
}

fn check_3d_conformity_n(
    label: &str,
    m: &Mesh,
    outer_half: f64,
    exp_vols: &[f64],
    vol_rel: f64,
    iface_check: &dyn Fn([f64; 3], u32, u32) -> bool,
) {
    let n_reg = exp_vols.len();
    assert_eq!(m.elem_region.len(), m.elems.len(), "{label}: elem_region len");
    let expected_regs: Vec<u32> = (0..n_reg as u32).collect();
    assert_eq!(m.regions_present(), expected_regs, "{label}: regions_present");

    let qual = compute_mesh_quality(m);
    assert!(
        qual.min_jacobian > 0.0,
        "{label}: expected positive min_jacobian, got {} (warnings: {:?})",
        qual.min_jacobian,
        qual.warnings
    );

    let is_tet = m.shape.linear() == ElemShape::Tet4;
    let mut vols = vec![0.0f64; n_reg];
    let mut sum_signed = 0.0f64;
    let mut sum_abs = 0.0f64;
    for (ei, e) in m.elems.iter().enumerate() {
        let r = m.elem_region_of(ei) as usize;
        let v = if is_tet {
            tet_volume(m.nodes[e[0] as usize], m.nodes[e[1] as usize], m.nodes[e[2] as usize], m.nodes[e[3] as usize])
        } else {
            // Hex volume via 6-pyramid decomposition about corner centroid
            let c = e[..8].iter().fold([0.0; 3], |acc, &nid| add(acc, m.nodes[nid as usize]));
            let c = [c[0] / 8.0, c[1] / 8.0, c[2] / 8.0];
            let mut sum = 0.0;
            for f in ElemShape::Hex8.faces() {
                let (a, b, d, g) = (
                    m.nodes[e[f[0]] as usize],
                    m.nodes[e[f[1]] as usize],
                    m.nodes[e[f[2]] as usize],
                    m.nodes[e[f[3]] as usize],
                );
                let fc = [
                    (a[0] + b[0] + d[0] + g[0]) * 0.25,
                    (a[1] + b[1] + d[1] + g[1]) * 0.25,
                    (a[2] + b[2] + d[2] + g[2]) * 0.25,
                ];
                sum += dot(sub(fc, c), cross(sub(b, a), sub(d, b))) / 3.0;
            }
            sum
        };
        assert!(v > 0.0, "{label}: non-positive 3D element volume {v}");
        sum_signed += v;
        sum_abs += v.abs();
        vols[r] += v;
    }
    close(sum_abs, sum_signed, 1e-12 * sum_abs, &format!("{label}: Σ|v| vs Σv (inverted elements)"));
    for (r, &exp_v) in exp_vols.iter().enumerate() {
        assert_rel_close(vols[r], exp_v, vol_rel, &format!("{label}: region {r} vol"));
    }
    let exp_total: f64 = exp_vols.iter().sum();
    assert_rel_close(sum_signed, exp_total, 1e-2, &format!("{label}: total vol"));

    // Check every element face for manifoldness, zero cracks, and identical shared node IDs
    let lin = m.shape.linear();
    let faces = lin.faces();
    let mut face_owners: HashMap<Vec<u32>, Vec<u32>> = HashMap::new();
    for (ei, e) in m.elems.iter().enumerate() {
        let reg = m.elem_region_of(ei);
        for f in faces {
            let mut key: Vec<u32> = f.iter().map(|&k| e[k]).collect();
            key.sort_unstable();
            face_owners.entry(key).or_default().push(reg);
        }
    }

    let mut shared_by_pair: HashMap<(u32, u32), usize> = HashMap::new();
    for (key, regs) in &face_owners {
        assert!(regs.len() == 1 || regs.len() == 2, "{label}: non-manifold face {key:?} with incidence {}", regs.len());
        if regs.len() == 1 {
            for &nid in key {
                let p = m.nodes[nid as usize];
                let d_out = (p[0].abs().max(p[1].abs()).max(p[2].abs()) - outer_half).abs();
                assert!(d_out <= 1e-4, "{label}: interior crack boundary node at {p:?}");
            }
        } else if regs[0] != regs[1] {
            let pair = (regs[0].min(regs[1]), regs[0].max(regs[1]));
            *shared_by_pair.entry(pair).or_insert(0) += 1;
            for &nid in key {
                let p = m.nodes[nid as usize];
                assert!(
                    iface_check(p, pair.0, pair.1),
                    "{label}: interface node {p:?} off interface between regions {pair:?}"
                );
            }
        }
    }
    let total_shared: usize = shared_by_pair.values().sum();
    assert!(total_shared > 4, "{label}: expected shared interface faces, got {total_shared}");
    for (&(a, b), &cnt) in &shared_by_pair {
        let if_facets = m.region_interface_facets(a, b);
        assert_eq!(if_facets.len(), cnt, "{label}: region_interface_facets({a}, {b}) count");
        for bf in &if_facets {
            let mut key: Vec<u32> = bf.nodes[..lin.faces()[0].len()].to_vec();
            key.sort_unstable();
            let owners = &face_owners[&key];
            assert_eq!(owners.len(), 2, "{label}: interface facet not shared");
            assert_ne!(owners[0], owners[1], "{label}: interface facet in same region");
        }
    }
    let _ = norm([0.0; 3]);
}

fn check_3d_conformity(
    label: &str,
    m: &Mesh,
    outer_half: f64,
    iface_pred: &dyn Fn([f64; 3]) -> f64,
    iface_tol: f64,
    exp_vols: [f64; 2],
    vol_rel: f64,
) {
    check_3d_conformity_n(label, m, outer_half, &exp_vols, vol_rel, &|p, _, _| iface_pred(p).abs() <= iface_tol);
}

#[test]
fn geom_multiregion_mesh() {
    let env = empty_env();

    // 1. 2D compound (square + inner disk) via mesh_asset (Tri3)
    let r2 = 0.15;
    let a_core_2d = PI * r2 * r2;
    let a_outer_2d = 0.6 * 0.6 - a_core_2d;
    let asset_2d = GeometryAsset {
        id: 1,
        name: "SquareWithDisk2D".into(),
        dim: GeomDim::D2,
        plane: Plane::default(),
        features: vec![
            GeomFeature {
                id: 1,
                name: "OuterSquare".into(),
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
                name: "InnerDisk".into(),
                enabled: true,
                op: BoolOpOrMod::Union,
                region: Some("core".into()),
                shape: GeomOp::Circle { center: v2_num([0.0, 0.0]), radius: ParamNum::Num(r2) },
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
            size: 0.05,
            min_size: 0.025,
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
    let m2_tri = mesh_asset(&asset_2d, &env).unwrap();
    check_2d_conformity("2D Tri3 mesh_asset", &m2_tri, 0.3, r2, 0.005, [a_outer_2d, a_core_2d], 0.04);

    // 1b. 2D Quad8 via mesh_asset
    let mut asset_2d_q8 = asset_2d.clone();
    asset_2d_q8.mesh_spec.as_mut().unwrap().shape = ElemShape::Quad8;
    let m2_q8 = mesh_asset(&asset_2d_q8, &env).unwrap();
    assert_eq!(m2_q8.shape, ElemShape::Quad8);
    assert!(m2_q8.elems.iter().all(|e| e.len() == 8));
    check_2d_conformity("2D Quad8 mesh_asset", &m2_q8, 0.3, r2, 0.005, [a_outer_2d, a_core_2d], 0.04);

    // 1c. 2D region order != feature order (core feature listed before outer feature)
    let mut asset_2d_reordered = asset_2d.clone();
    asset_2d_reordered.features.reverse();
    let m2_reord = mesh_asset(&asset_2d_reordered, &env).unwrap();
    check_2d_conformity("2D Tri3 reordered features", &m2_reord, 0.3, r2, 0.005, [a_outer_2d, a_core_2d], 0.04);

    // Also verify mesh_multiregion_2d directly with Quad4
    let reg_outer = Region::new(&[FeFeature {
        op: omp::fe::BoolOp::Union,
        shape: FeShape::Rect { center: [0.0, 0.0], size: [0.6, 0.6], angle: 0.0 },
    }])
    .unwrap();
    let reg_core =
        Region::new(&[FeFeature { op: omp::fe::BoolOp::Union, shape: FeShape::Circle { center: [0.0, 0.0], r: r2 } }])
            .unwrap();
    let m2_quad = mesh_multiregion_2d(
        &[(0, reg_outer), (1, reg_core)],
        &MeshParams { shape: ElemShape::Quad4, size: 0.05, min_size: 0.025, growth: 1.4 },
        None,
    )
    .unwrap();
    check_2d_conformity("2D Quad4 mesh_multiregion_2d", &m2_quad, 0.3, r2, 0.005, [a_outer_2d, a_core_2d], 0.04);

    // 2. 3D curved compound (outer box + inner sphere) via mesh_asset -> mesh_multiregion_3d (Tet4)
    let r3: f64 = 0.1;
    let v_core_sph = (4.0 / 3.0) * PI * r3.powi(3);
    let v_outer_sph = 0.4f64.powi(3) - v_core_sph;
    let asset_3d = GeometryAsset {
        id: 2,
        name: "BoxWithSphereCore3D".into(),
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
                name: "InnerSphere".into(),
                enabled: true,
                op: BoolOpOrMod::Union,
                region: Some("core".into()),
                shape: GeomOp::Sphere { center: v3_num([0.0; 3]), radius: ParamNum::Num(r3) },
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
            size: 0.035,
            min_size: 0.02,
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
    let m3_tet = mesh_asset(&asset_3d, &env).unwrap();
    // Chord error of piecewise-linear tet facets on r = 0.1 sphere at min_size = 0.02 is O(h^2/r^2) <= 4-5%
    check_3d_conformity(
        "3D Tet4 mesh_asset",
        &m3_tet,
        0.2,
        &|p| (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() - r3,
        0.006,
        [v_outer_sph, v_core_sph],
        0.05,
    );

    // 2b. 3D Tet10 via mesh_asset
    let mut asset_3d_t10 = asset_3d.clone();
    asset_3d_t10.mesh_spec.as_mut().unwrap().shape = ElemShape::Tet10;
    let m3_t10 = mesh_asset(&asset_3d_t10, &env).unwrap();
    assert_eq!(m3_t10.shape, ElemShape::Tet10);
    assert!(m3_t10.elems.iter().all(|e| e.len() == 10));
    check_3d_conformity(
        "3D Tet10 mesh_asset",
        &m3_t10,
        0.2,
        &|p| (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() - r3,
        0.006,
        [v_outer_sph, v_core_sph],
        0.05,
    );

    // 2c. 3D region order != feature order (core sphere feature listed before outer box feature)
    let mut asset_3d_reordered = asset_3d.clone();
    asset_3d_reordered.features.reverse();
    let m3_reord = mesh_asset(&asset_3d_reordered, &env).unwrap();
    check_3d_conformity(
        "3D Tet4 reordered features",
        &m3_reord,
        0.2,
        &|p| (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() - r3,
        0.006,
        [v_outer_sph, v_core_sph],
        0.05,
    );

    // 3. 3D structured Hex8 & Hex20 multi-region (outer box + inner core box) via mesh_multiregion_3d
    let sol_outer = Solid::new(&[FeFeature {
        op: omp::fe::BoolOp::Union,
        shape: FeShape::Box { center: [0.0; 3], size: [0.4, 0.4, 0.4], rot: [0.0; 3] },
    }])
    .unwrap();
    let sol_inner = Solid::new(&[FeFeature {
        op: omp::fe::BoolOp::Union,
        shape: FeShape::Box { center: [0.0; 3], size: [0.16, 0.16, 0.16], rot: [0.0; 3] },
    }])
    .unwrap();
    let m3_hex = mesh_multiregion_3d(
        &[(0, sol_outer.clone()), (1, sol_inner.clone())],
        &MeshParams { shape: ElemShape::Hex8, size: 0.04, min_size: 0.04, growth: 1.3 },
        None,
    )
    .unwrap();
    let v_core_box = 0.16f64.powi(3);
    let v_outer_box = 0.4f64.powi(3) - v_core_box;
    check_3d_conformity(
        "3D Hex8 mesh_multiregion_3d",
        &m3_hex,
        0.2,
        &|p| p[0].abs().max(p[1].abs()).max(p[2].abs()) - 0.08,
        1e-6,
        [v_outer_box, v_core_box],
        1e-9,
    );

    let m3_h20 = mesh_multiregion_3d(
        &[(0, sol_outer), (1, sol_inner)],
        &MeshParams { shape: ElemShape::Hex20, size: 0.04, min_size: 0.04, growth: 1.3 },
        None,
    )
    .unwrap();
    assert_eq!(m3_h20.shape, ElemShape::Hex20);
    assert!(m3_h20.elems.iter().all(|e| e.len() == 20));
    check_3d_conformity(
        "3D Hex20 mesh_multiregion_3d",
        &m3_h20,
        0.2,
        &|p| p[0].abs().max(p[1].abs()).max(p[2].abs()) - 0.08,
        1e-6,
        [v_outer_box, v_core_box],
        1e-9,
    );

    // 4. 2D 3-region triple junction (left half reg 0, right half reg 1, central disk reg 2)
    let a_disk = PI * r2 * r2;
    let a_half = 0.3 * 0.6 - 0.5 * a_disk;
    let asset_2d_3reg = GeometryAsset {
        id: 3,
        name: "TripleJunction2D".into(),
        dim: GeomDim::D2,
        plane: Plane::default(),
        features: vec![
            GeomFeature {
                id: 1,
                name: "LeftBg".into(),
                enabled: true,
                op: BoolOpOrMod::Union,
                region: Some("left".into()),
                shape: GeomOp::Rect {
                    center: v2_num([0.0, 0.0]),
                    size: v2_num([0.6, 0.6]),
                    angle_deg: ParamNum::Num(0.0),
                },
            },
            GeomFeature {
                id: 2,
                name: "RightHalf".into(),
                enabled: true,
                op: BoolOpOrMod::Union,
                region: Some("right".into()),
                shape: GeomOp::Rect {
                    center: v2_num([0.15, 0.0]),
                    size: v2_num([0.3, 0.6]),
                    angle_deg: ParamNum::Num(0.0),
                },
            },
            GeomFeature {
                id: 3,
                name: "CoreDisk".into(),
                enabled: true,
                op: BoolOpOrMod::Union,
                region: Some("core".into()),
                shape: GeomOp::Circle { center: v2_num([0.0, 0.0]), radius: ParamNum::Num(r2) },
            },
        ],
        regions: vec![
            RegionTag { name: "left".into(), color: None, note: String::new() },
            RegionTag { name: "right".into(), color: None, note: String::new() },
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
        next_feature_id: 0,
        cad_link: None,
        cad_source: None,
        persistent_face_names: Vec::new(),
        external_script: None,
    };
    let m2_3reg = mesh_asset(&asset_2d_3reg, &env).unwrap();
    check_2d_conformity_n(
        "2D 3-region triple junction",
        &m2_3reg,
        0.3,
        &[a_half, a_half, a_disk],
        0.05,
        &|p, ra, rb| match (ra, rb) {
            (0, 1) => p[0].abs() <= 0.005,
            (_, 2) => ((p[0] * p[0] + p[1] * p[1]).sqrt() - r2).abs() <= 0.005,
            _ => false,
        },
    );

    // 5. 3D 3-region triple junction (left half reg 0, right half reg 1, central sphere reg 2)
    let v_sph = (4.0 / 3.0) * PI * r3.powi(3);
    let v_half = 0.5 * 0.4f64.powi(3) - 0.5 * v_sph;
    let asset_3d_3reg = GeometryAsset {
        id: 4,
        name: "TripleJunction3D".into(),
        dim: GeomDim::D3,
        plane: Plane::default(),
        features: vec![
            GeomFeature {
                id: 1,
                name: "LeftBg".into(),
                enabled: true,
                op: BoolOpOrMod::Union,
                region: Some("left".into()),
                shape: GeomOp::Box { center: v3_num([0.0; 3]), size: v3_num([0.4; 3]), rot_deg: v3_num([0.0; 3]) },
            },
            GeomFeature {
                id: 2,
                name: "RightHalf".into(),
                enabled: true,
                op: BoolOpOrMod::Union,
                region: Some("right".into()),
                shape: GeomOp::Box {
                    center: v3_num([0.1, 0.0, 0.0]),
                    size: v3_num([0.2, 0.4, 0.4]),
                    rot_deg: v3_num([0.0; 3]),
                },
            },
            GeomFeature {
                id: 3,
                name: "CoreSphere".into(),
                enabled: true,
                op: BoolOpOrMod::Union,
                region: Some("core".into()),
                shape: GeomOp::Sphere { center: v3_num([0.0; 3]), radius: ParamNum::Num(r3) },
            },
        ],
        regions: vec![
            RegionTag { name: "left".into(), color: None, note: String::new() },
            RegionTag { name: "right".into(), color: None, note: String::new() },
            RegionTag { name: "core".into(), color: None, note: String::new() },
        ],
        interfaces: Vec::new(),
        mesh_spec: Some(MeshSpec {
            enabled: true,
            shape: ElemShape::Tet4,
            preset: None,
            size: 0.035,
            min_size: 0.02,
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
    let m3_3reg = mesh_asset(&asset_3d_3reg, &env).unwrap();
    check_3d_conformity_n(
        "3D 3-region triple junction",
        &m3_3reg,
        0.2,
        &[v_half, v_half, v_sph],
        0.05,
        &|p, ra, rb| match (ra, rb) {
            (0, 1) => p[0].abs() <= 0.006,
            (_, 2) => ((p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() - r3).abs() <= 0.006,
            _ => false,
        },
    );

    // 6. 3D 4-region quadruple junction (x<0,y<0 reg 0; x>=0,y<0 reg 1; y>=0 reg 2; sphere r=0.1 reg 3)
    let v_quad = 0.25 * 0.4f64.powi(3) - 0.25 * v_sph;
    let asset_3d_4reg = GeometryAsset {
        id: 5,
        name: "QuadrupleJunction3D".into(),
        dim: GeomDim::D3,
        plane: Plane::default(),
        features: vec![
            GeomFeature {
                id: 1,
                name: "Q_negX_negY".into(),
                enabled: true,
                op: BoolOpOrMod::Union,
                region: Some("r0".into()),
                shape: GeomOp::Box { center: v3_num([0.0; 3]), size: v3_num([0.4; 3]), rot_deg: v3_num([0.0; 3]) },
            },
            GeomFeature {
                id: 2,
                name: "Q_posX".into(),
                enabled: true,
                op: BoolOpOrMod::Union,
                region: Some("r1".into()),
                shape: GeomOp::Box {
                    center: v3_num([0.1, 0.0, 0.0]),
                    size: v3_num([0.2, 0.4, 0.4]),
                    rot_deg: v3_num([0.0; 3]),
                },
            },
            GeomFeature {
                id: 3,
                name: "Q_posY".into(),
                enabled: true,
                op: BoolOpOrMod::Union,
                region: Some("r2".into()),
                shape: GeomOp::Box {
                    center: v3_num([0.0, 0.1, 0.0]),
                    size: v3_num([0.4, 0.2, 0.4]),
                    rot_deg: v3_num([0.0; 3]),
                },
            },
            GeomFeature {
                id: 4,
                name: "CoreSphere".into(),
                enabled: true,
                op: BoolOpOrMod::Union,
                region: Some("r3".into()),
                shape: GeomOp::Sphere { center: v3_num([0.0; 3]), radius: ParamNum::Num(r3) },
            },
        ],
        regions: vec![
            RegionTag { name: "r0".into(), color: None, note: String::new() },
            RegionTag { name: "r1".into(), color: None, note: String::new() },
            RegionTag { name: "r2".into(), color: None, note: String::new() },
            RegionTag { name: "r3".into(), color: None, note: String::new() },
        ],
        interfaces: Vec::new(),
        mesh_spec: Some(MeshSpec {
            enabled: true,
            shape: ElemShape::Tet4,
            preset: None,
            size: 0.035,
            min_size: 0.02,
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
    let m3_4reg = mesh_asset(&asset_3d_4reg, &env).unwrap();
    check_3d_conformity_n(
        "3D 4-region quadruple junction",
        &m3_4reg,
        0.2,
        &[v_quad, v_quad, v_half, v_sph],
        0.05,
        &|p, ra, rb| match (ra, rb) {
            (0, 1) => p[0].abs() <= 0.006,
            (0, 2) | (1, 2) => p[1].abs() <= 0.006,
            (_, 3) => ((p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() - r3).abs() <= 0.006,
            _ => false,
        },
    );
}
