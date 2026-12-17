//! Boolean solids & mass properties: `eval_preview` / `CadMassProps` volume, centroid, and
//! inertia tensor against closed-form analytic integrals (negative-product convention
//! `I_xy = -∫ x y dV`).
//!
//! References:
//! 1. Sphere r = 0.5 m minus first-octant box [0, 0.6]^3:
//!    V = (7/8) * (4/3) * pi * r^3 = 7*pi/48 ≈ 0.45814893 m^3,
//!    centroid = (-3/56 * r, -3/56 * r, -3/56 * r) = (-3/112, -3/112, -3/112) m,
//!    I_xx,cm = (7/15) * pi * r^5 - 2 * V * c_x^2,
//!    I_xy,cm = r^5 / 15 + V * c_x * c_y.
//! 2. Hollow cylinder (R_o = 0.2 m, R_i = 0.1 m, h = 0.5 m along Z):
//!    V = pi * (R_o^2 - R_i^2) * h = 0.015 * pi ≈ 0.04712389 m^3,
//!    I_zz = 0.5 * V * (R_o^2 + R_i^2), I_xx = I_yy = (1/12) * V * (3*(R_o^2 + R_i^2) + h^2).
//! 3. Overlapping boxes A = [-0.3, 0.1] x [-0.1, 0.1]^2, B = [-0.1, 0.3] x [-0.1, 0.1]^2:
//!    Union V = 0.6 * 0.2 * 0.2 = 0.024 m^3; Intersect V = 0.2^3 = 0.008 m^3.
//! 4. Rotated box (a = 0.4, b = 0.2, c = 0.1 m, rot_z = 30 deg):
//!    V = 0.008 m^3, I_1 = V(b^2+c^2)/12, I_2 = V(a^2+c^2)/12, I_3 = V(a^2+b^2)/12,
//!    I_xx = I_1 cos^2(30) + I_2 sin^2(30), I_xy = -0.5*(I_2 - I_1)*sin(60).

use crate::common::*;
use omp::chrono::cad::{CadBoolOp, CadMassProps, CadShape};
use omp::chrono::cad_available;
use omp::fe::Plane;
use omp::fe::geom::{rot_matrix, sub};
use omp::fe::select::DEFAULT_CREASE_ANGLE;
use omp::geom::eval::{empty_env, eval_asset, eval_preview, mass_props_from_tris};
use omp::geom::mesh::mesh_asset;
use omp::geom::{BoolOpOrMod, GeomDim, GeomFeature, GeomOp, GeometryAsset, MeshSpec, ParamNum, v3_num};
use std::f64::consts::PI;

fn make_asset(name: &str, feats: Vec<(BoolOpOrMod, GeomOp)>) -> GeometryAsset {
    GeometryAsset {
        id: 1,
        name: name.into(),
        dim: GeomDim::D3,
        plane: Plane::default(),
        features: feats
            .into_iter()
            .enumerate()
            .map(|(idx, (op, shape))| GeomFeature {
                id: idx as u32 + 1,
                name: format!("F{}", idx + 1),
                enabled: true,
                op,
                region: None,
                shape,
            })
            .collect(),
        regions: Vec::new(),
        interfaces: Vec::new(),
        mesh_spec: None,
        node_overrides: Vec::new(),
        next_feature_id: 0,
        cad_link: None,
        cad_source: None,
        persistent_face_names: Vec::new(),
        external_script: None,
    }
}

fn check_props(label: &str, p: &CadMassProps, exp_v: f64, exp_c: [f64; 3], exp_i: [f64; 6], tols: [f64; 3]) {
    let [v_rel, c_abs, i_rel] = tols;
    assert!(
        rel(p.volume, exp_v) <= v_rel,
        "{label}: volume {} vs expected {exp_v} (rel {:.4e} > {v_rel})",
        p.volume,
        rel(p.volume, exp_v)
    );
    for k in 0..3 {
        assert!(
            (p.centroid[k] - exp_c[k]).abs() <= c_abs,
            "{label}: centroid[{k}] {} vs expected {}",
            p.centroid[k],
            exp_c[k]
        );
    }
    let scale = exp_i[0].abs().max(exp_i[1].abs()).max(exp_i[2].abs()).max(1e-12);
    for k in 0..6 {
        let err = (p.inertia[k] - exp_i[k]).abs();
        assert!(
            err <= i_rel * scale,
            "{label}: inertia[{k}] {} vs expected {} (err {err:.4e} > {:.4e})",
            p.inertia[k],
            exp_i[k],
            i_rel * scale
        );
    }
}

#[test]
fn geom_boolean_ops() {
    let env = empty_env();

    // 1. Sphere r = 0.5 minus first-octant box [0, 0.6]^3
    let r: f64 = 0.5;
    let v_sph_cut = (7.0 / 6.0) * PI * r.powi(3);
    let c_sph_cut = -3.0 * r / 56.0;
    let ixx_sph_cut = (7.0 / 15.0) * PI * r.powi(5) - 2.0 * v_sph_cut * c_sph_cut * c_sph_cut;
    let ixy_sph_cut = r.powi(5) / 15.0 + v_sph_cut * c_sph_cut * c_sph_cut;
    let cats_eye = make_asset(
        "CatsEye",
        vec![
            (BoolOpOrMod::Union, GeomOp::Sphere { center: v3_num([0.0; 3]), radius: ParamNum::Num(r) }),
            (
                BoolOpOrMod::Subtract,
                GeomOp::Box { center: v3_num([0.3; 3]), size: v3_num([0.6; 3]), rot_deg: v3_num([0.0; 3]) },
            ),
        ],
    );
    let prev = eval_preview(&cats_eye, &env, None).unwrap();
    let (vr, ca, ir) = if prev.used_occt { (1e-5, 1e-5, 1e-4) } else { (0.06, 0.015, 0.08) };
    check_props(
        "cats_eye preview",
        &prev.props,
        v_sph_cut,
        [c_sph_cut; 3],
        [ixx_sph_cut, ixx_sph_cut, ixx_sph_cut, ixy_sph_cut, ixy_sph_cut, ixy_sph_cut],
        [vr, ca, ir],
    );

    // Pure-Rust fallback check on surface triangles from fe::mesh (Tet4 polyhedral discretization)
    let rust_cats = part(
        PartDim::Solid,
        vec![
            u(Shape::Sphere { center: [0.0; 3], r }),
            s(Shape::Box { center: [0.3; 3], size: [0.6; 3], rot: [0.0; 3] }),
        ],
    );
    let m_cats =
        fe::mesh(&rust_cats, &MeshParams { shape: ElemShape::Tet4, size: 0.04, min_size: 0.02, growth: 1.4 }).unwrap();
    let p_cats_rust = mass_props_from_tris(&m_cats.nodes, &m_cats.tris);
    // Chord error of curved surface tessellation at h = 0.04 m (O(h^2/r^2)) allows 2% volume, 4% inertia
    check_props(
        "cats_eye pure-Rust mass_props_from_tris",
        &p_cats_rust,
        v_sph_cut,
        [c_sph_cut; 3],
        [ixx_sph_cut, ixx_sph_cut, ixx_sph_cut, ixy_sph_cut, ixy_sph_cut, ixy_sph_cut],
        [0.02, 0.003, 0.04],
    );

    // 2. Cylinder with concentric bore
    let (ro, ri, h) = (0.2, 0.1, 0.5);
    let v_tube = PI * (ro * ro - ri * ri) * h;
    let izz_tube = 0.5 * v_tube * (ro * ro + ri * ri);
    let ixx_tube = (1.0 / 12.0) * v_tube * (3.0 * (ro * ro + ri * ri) + h * h);
    let tube_asset = make_asset(
        "Tube",
        vec![
            (
                BoolOpOrMod::Union,
                GeomOp::Cylinder {
                    a: v3_num([0.0, 0.0, -0.5 * h]),
                    b: v3_num([0.0, 0.0, 0.5 * h]),
                    radius: ParamNum::Num(ro),
                },
            ),
            (
                BoolOpOrMod::Subtract,
                GeomOp::Cylinder {
                    a: v3_num([0.0, 0.0, -0.6 * h]),
                    b: v3_num([0.0, 0.0, 0.6 * h]),
                    radius: ParamNum::Num(ri),
                },
            ),
        ],
    );
    let prev_tube = eval_preview(&tube_asset, &env, None).unwrap();
    let (vr, ca, ir) = if prev_tube.used_occt { (1e-5, 1e-5, 1e-4) } else { (0.08, 0.01, 0.10) };
    check_props(
        "tube preview",
        &prev_tube.props,
        v_tube,
        [0.0; 3],
        [ixx_tube, ixx_tube, izz_tube, 0.0, 0.0, 0.0],
        [vr, ca, ir],
    );

    let rust_tube = part(
        PartDim::Solid,
        vec![
            u(Shape::Cylinder { a: [0.0, 0.0, -0.5 * h], b: [0.0, 0.0, 0.5 * h], r: ro }),
            s(Shape::Cylinder { a: [0.0, 0.0, -0.6 * h], b: [0.0, 0.0, 0.6 * h], r: ri }),
        ],
    );
    let m_tube =
        fe::mesh(&rust_tube, &MeshParams { shape: ElemShape::Tet4, size: 0.03, min_size: 0.015, growth: 1.4 }).unwrap();
    let p_tube_rust = mass_props_from_tris(&m_tube.nodes, &m_tube.tris);
    check_props(
        "tube pure-Rust mass_props_from_tris",
        &p_tube_rust,
        v_tube,
        [0.0; 3],
        [ixx_tube, ixx_tube, izz_tube, 0.0, 0.0, 0.0],
        [0.02, 0.002, 0.04],
    );

    // 3. Boolean Union & Intersect of overlapping boxes
    let union_asset = make_asset(
        "UnionBoxes",
        vec![
            (
                BoolOpOrMod::Union,
                GeomOp::Box {
                    center: v3_num([-0.1, 0.0, 0.0]),
                    size: v3_num([0.4, 0.2, 0.2]),
                    rot_deg: v3_num([0.0; 3]),
                },
            ),
            (
                BoolOpOrMod::Union,
                GeomOp::Box {
                    center: v3_num([0.1, 0.0, 0.0]),
                    size: v3_num([0.4, 0.2, 0.2]),
                    rot_deg: v3_num([0.0; 3]),
                },
            ),
        ],
    );
    let prev_union = eval_preview(&union_asset, &env, None).unwrap();
    let v_un = 0.6 * 0.2 * 0.2;
    let i_un = [v_un / 12.0 * 0.08, v_un / 12.0 * 0.40, v_un / 12.0 * 0.40, 0.0, 0.0, 0.0];
    let (vr, ca, ir) = if prev_union.used_occt { (1e-9, 1e-9, 1e-9) } else { (0.06, 0.01, 0.08) };
    check_props("union boxes preview", &prev_union.props, v_un, [0.0; 3], i_un, [vr, ca, ir]);

    let inter_asset = make_asset(
        "IntersectBoxes",
        vec![
            (
                BoolOpOrMod::Union,
                GeomOp::Box {
                    center: v3_num([-0.1, 0.0, 0.0]),
                    size: v3_num([0.4, 0.2, 0.2]),
                    rot_deg: v3_num([0.0; 3]),
                },
            ),
            (
                BoolOpOrMod::Intersect,
                GeomOp::Box {
                    center: v3_num([0.1, 0.0, 0.0]),
                    size: v3_num([0.4, 0.2, 0.2]),
                    rot_deg: v3_num([0.0; 3]),
                },
            ),
        ],
    );
    let prev_inter = eval_preview(&inter_asset, &env, None).unwrap();
    let v_in = 0.2 * 0.2 * 0.2;
    let i_in = [v_in / 12.0 * 0.08; 3];
    let (vr, ca, ir) = if prev_inter.used_occt { (1e-9, 1e-9, 1e-9) } else { (0.06, 0.01, 0.08) };
    check_props(
        "intersect boxes preview",
        &prev_inter.props,
        v_in,
        [0.0; 3],
        [i_in[0], i_in[1], i_in[2], 0.0, 0.0, 0.0],
        [vr, ca, ir],
    );

    let rust_inter = part(
        PartDim::Solid,
        vec![
            u(Shape::Box { center: [-0.1, 0.0, 0.0], size: [0.4, 0.2, 0.2], rot: [0.0; 3] }),
            Feature {
                op: BoolOp::Intersect,
                shape: Shape::Box { center: [0.1, 0.0, 0.0], size: [0.4, 0.2, 0.2], rot: [0.0; 3] },
            },
        ],
    );
    let m_inter =
        fe::mesh(&rust_inter, &MeshParams { shape: ElemShape::Tet4, size: 0.04, min_size: 0.04, growth: 1.4 }).unwrap();
    let p_inter_rust = mass_props_from_tris(&m_inter.nodes, &m_inter.tris);
    check_props(
        "intersect boxes pure-Rust mass_props_from_tris",
        &p_inter_rust,
        v_in,
        [0.0; 3],
        [i_in[0], i_in[1], i_in[2], 0.0, 0.0, 0.0],
        [1e-9, 1e-9, 1e-9],
    );

    // 4. Rotated box I_xx, I_xy
    let (a, b_dim, c_dim) = (0.4, 0.2, 0.1);
    let theta = 30.0f64.to_radians();
    let v_rot = a * b_dim * c_dim;
    let i1 = v_rot / 12.0 * (b_dim * b_dim + c_dim * c_dim);
    let i2 = v_rot / 12.0 * (a * a + c_dim * c_dim);
    let i3 = v_rot / 12.0 * (a * a + b_dim * b_dim);
    let (st, ct) = theta.sin_cos();
    let ixx_rot = i1 * ct * ct + i2 * st * st;
    let iyy_rot = i1 * st * st + i2 * ct * ct;
    let ixy_rot = -0.5 * (i2 - i1) * (2.0 * theta).sin();
    let rot_asset = make_asset(
        "RotatedBox",
        vec![(
            BoolOpOrMod::Union,
            GeomOp::Box {
                center: v3_num([0.0; 3]),
                size: v3_num([a, b_dim, c_dim]),
                rot_deg: v3_num([0.0, 0.0, 30.0]),
            },
        )],
    );
    let prev_rot = eval_preview(&rot_asset, &env, None).unwrap();
    let (vr, ca, ir) = if prev_rot.used_occt { (1e-9, 1e-9, 1e-9) } else { (0.06, 0.01, 0.08) };
    check_props(
        "rotated box preview",
        &prev_rot.props,
        v_rot,
        [0.0; 3],
        [ixx_rot, iyy_rot, i3, ixy_rot, 0.0, 0.0],
        [vr, ca, ir],
    );

    let rust_rot =
        part(PartDim::Solid, vec![u(Shape::Box { center: [0.0; 3], size: [a, b_dim, c_dim], rot: [0.0, 0.0, 30.0] })]);
    let m_rot =
        fe::mesh(&rust_rot, &MeshParams { shape: ElemShape::Tet4, size: 0.03, min_size: 0.03, growth: 1.4 }).unwrap();
    let p_rot_rust = mass_props_from_tris(&m_rot.nodes, &m_rot.tris);
    check_props(
        "rotated box pure-Rust mass_props_from_tris",
        &p_rot_rust,
        v_rot,
        [0.0; 3],
        [ixx_rot, iyy_rot, i3, ixy_rot, 0.0, 0.0],
        [1e-9, 1e-9, 1e-9],
    );

    // 5. Direct OCCT CadShape boolean verification when available
    if cad_available() {
        let s = CadShape::make_sphere([0.0; 3], r).unwrap();
        let bx = CadShape::make_box([0.3; 3], [0.6; 3], [0.0; 3]).unwrap();
        let cut = s.boolean(&bx, CadBoolOp::Cut).unwrap();
        let mp = cut.mass_props().unwrap();
        check_props(
            "OCCT CadShape cut",
            &mp,
            v_sph_cut,
            [c_sph_cut; 3],
            [ixx_sph_cut, ixx_sph_cut, ixx_sph_cut, ixy_sph_cut, ixy_sph_cut, ixy_sph_cut],
            [1e-6, 1e-6, 1e-5],
        );
    }
}

#[test]
fn geom_eval_asset_rotated_box_regions_3d() {
    let env = empty_env();
    let (a, b_dim, c_dim) = (0.4, 0.2, 0.1);
    let (hx, hy, hz) = (0.5 * a, 0.5 * b_dim, 0.5 * c_dim);
    let v_box = a * b_dim * c_dim;
    let i1 = v_box / 12.0 * (b_dim * b_dim + c_dim * c_dim);
    let i2 = v_box / 12.0 * (a * a + c_dim * c_dim);
    let i3 = v_box / 12.0 * (a * a + b_dim * b_dim);

    let cases: [(&str, [f64; 3], bool); 4] = [
        ("Box rot_z 30", [0.0, 0.0, 30.0], false),
        ("Box + Transform rot_z 30", [0.0, 0.0, 30.0], true),
        ("Box rot_y 30", [0.0, 30.0, 0.0], false),
        ("Box + Transform rot_y 30", [0.0, 30.0, 0.0], true),
    ];

    for (label, rot_deg, via_transform) in cases {
        let feats = if via_transform {
            vec![
                (
                    BoolOpOrMod::Union,
                    GeomOp::Box {
                        center: v3_num([0.0; 3]),
                        size: v3_num([a, b_dim, c_dim]),
                        rot_deg: v3_num([0.0; 3]),
                    },
                ),
                (
                    BoolOpOrMod::Modify,
                    GeomOp::Transform {
                        translate: v3_num([0.0; 3]),
                        rot_deg: v3_num(rot_deg),
                        scale: ParamNum::Num(1.0),
                    },
                ),
            ]
        } else {
            vec![(
                BoolOpOrMod::Union,
                GeomOp::Box { center: v3_num([0.0; 3]), size: v3_num([a, b_dim, c_dim]), rot_deg: v3_num(rot_deg) },
            )]
        };
        let mut asset = make_asset(label, feats);
        asset.mesh_spec = Some(MeshSpec {
            enabled: true,
            shape: ElemShape::Tet4,
            preset: None,
            size: 0.04,
            min_size: 0.04,
            growth: 1.4,
            auto_refine: false,
            crease_angle: DEFAULT_CREASE_ANGLE,
            ext: Default::default(),
        });

        let outcome = eval_asset(&asset, &env, None).unwrap();
        assert_eq!(outcome.regions_3d.len(), 1, "{label}: expected 1 Solid in regions_3d");
        let solid = &outcome.regions_3d[0].1;

        // Analytic AABB half-extents of R * [±hx, ±hy, ±hz]
        let r = rot_matrix(rot_deg);
        let exp_half = [
            r[0][0].abs() * hx + r[0][1].abs() * hy + r[0][2].abs() * hz,
            r[1][0].abs() * hx + r[1][1].abs() * hy + r[1][2].abs() * hz,
            r[2][0].abs() * hx + r[2][1].abs() * hy + r[2][2].abs() * hz,
        ];
        let bb = solid.bbox();
        for k in 0..3 {
            assert!(
                (bb.lo[k] + exp_half[k]).abs() < 1e-12,
                "{label}: regions_3d bbox lo[{k}] = {} vs {}",
                bb.lo[k],
                -exp_half[k]
            );
            assert!(
                (bb.hi[k] - exp_half[k]).abs() < 1e-12,
                "{label}: regions_3d bbox hi[{k}] = {} vs {}",
                bb.hi[k],
                exp_half[k]
            );
        }

        // Verify SDF vanishes on rotated +x face center R * [hx, 0, 0]
        let rx_face = [r[0][0] * hx, r[1][0] * hx, r[2][0] * hx];
        assert!(
            solid.sdf(rx_face).abs() < 1e-12,
            "{label}: rotated +x face center {rx_face:?} should have sdf=0, got {}",
            solid.sdf(rx_face)
        );
        // Unrotated [hx, hy, 0] must be strictly outside (sdf > 0) for 30 deg Z or Y rotation
        assert!(
            solid.sdf([hx, hy, 0.0]) > 1e-3,
            "{label}: unrotated [hx,hy,0] must be outside rotated box (sdf={})",
            solid.sdf([hx, hy, 0.0])
        );

        // Analytic rotated inertia tensor I_world = R * diag(I1, I2, I3) * R^T
        let diag = [i1, i2, i3];
        let mut iw = [[0.0; 3]; 3];
        for p in 0..3 {
            for q in 0..3 {
                iw[p][q] = (0..3).map(|m| r[p][m] * diag[m] * r[q][m]).sum();
            }
        }
        let exp_i = [iw[0][0], iw[1][1], iw[2][2], iw[0][1], iw[0][2], iw[1][2]];

        // Verify preview mass properties
        let (vr, ca, ir) = if outcome.used_occt { (1e-9, 1e-9, 1e-9) } else { (0.06, 0.01, 0.08) };
        check_props(&format!("{label} preview"), &outcome.preview.props, v_box, [0.0; 3], exp_i, [vr, ca, ir]);

        // Verify Tet4 mesh built from regions_3d reproduces exact polyhedral volume, inertia, and bbox
        let mesh = mesh_asset(&asset, &env).unwrap();
        let props_mesh = mass_props_from_tris(&mesh.nodes, &mesh.tris);
        check_props(&format!("{label} mesh"), &props_mesh, v_box, [0.0; 3], exp_i, [1e-9, 1e-9, 1e-9]);
        let mbb = mesh.bbox();
        let diff_lo = sub(mbb.lo, [-exp_half[0], -exp_half[1], -exp_half[2]]);
        let diff_hi = sub(mbb.hi, exp_half);
        for k in 0..3 {
            assert!(diff_lo[k].abs() < 1e-9, "{label}: mesh bbox lo[{k}] diff {}", diff_lo[k]);
            assert!(diff_hi[k].abs() < 1e-9, "{label}: mesh bbox hi[{k}] diff {}", diff_hi[k]);
        }
    }
}
