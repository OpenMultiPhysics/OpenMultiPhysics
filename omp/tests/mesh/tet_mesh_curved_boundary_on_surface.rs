//! Mesher check: tetrahedral meshes of curved CSG solids conform to the true surface. Every
//! boundary node (corner and mid-edge) lies on the exact surface, sharp edges are kept (no
//! boundary face cuts across a sharp edge of the solid), all elements are positively oriented with
//! det J > 0 at every node of the quadratic elements, the worst element is not a sliver and the
//! mesh volume matches the analytic one. Geometries: a plate with a through hole (box ∖
//! cylinder), a sphere and a block with a spherical pocket and a fillet-like cylindrical edge.

use crate::common::*;
use std::f64::consts::PI;

/// Corner-tet volume, smallest quality and the curved (Tet10) volume and smallest det J.
struct Stats {
    vol_lin: f64,
    vol: f64,
    min_q: f64,
    min_det: f64,
}

/// Gradients of the Tet10 shape functions (Chrono order: corners, mid-edges 01 12 20 03 13 23)
/// at the barycentric point `l` with respect to (ξ, η, ζ) = (L1, L2, L3), L0 = 1 − ξ − η − ζ.
fn tet10_jac(x: &[[f64; 3]], l: [f64; 4]) -> f64 {
    // dN/dL for each node, then chain rule dL0 = −(dξ + dη + dζ)
    let mut dn = [[0.0f64; 4]; 10];
    for i in 0..4 {
        dn[i][i] = 4.0 * l[i] - 1.0;
    }
    let edges = [[0, 1], [1, 2], [2, 0], [0, 3], [1, 3], [2, 3]];
    for (k, e) in edges.iter().enumerate() {
        dn[4 + k][e[0]] = 4.0 * l[e[1]];
        dn[4 + k][e[1]] = 4.0 * l[e[0]];
    }
    let mut j = [[0.0f64; 3]; 3];
    for n in 0..10 {
        for c in 0..3 {
            let d = dn[n][c + 1] - dn[n][0];
            for r in 0..3 {
                j[r][c] += x[n][r] * d;
            }
        }
    }
    j[0][0] * (j[1][1] * j[2][2] - j[1][2] * j[2][1]) - j[0][1] * (j[1][0] * j[2][2] - j[1][2] * j[2][0])
        + j[0][2] * (j[1][0] * j[2][1] - j[1][1] * j[2][0])
}

fn stats(m: &fe::Mesh) -> Stats {
    let mut st = Stats { vol_lin: 0.0, vol: 0.0, min_q: f64::INFINITY, min_det: f64::INFINITY };
    for e in &m.elems {
        let p: Vec<[f64; 3]> = e.iter().map(|i| m.nodes[*i as usize]).collect();
        let v = tet_volume(p[0], p[1], p[2], p[3]);
        st.vol_lin += v;
        st.min_q = st.min_q.min(fe::mesh3d::tet_quality(p[0], p[1], p[2], p[3]));
        if e.len() == 10 {
            // det J (= 6 V for the straight tetrahedron) at the nodes and the centroid
            let mut pts: Vec<[f64; 4]> = (0..4)
                .map(|i| {
                    let mut l = [0.0; 4];
                    l[i] = 1.0;
                    l
                })
                .collect();
            for e2 in [[0, 1], [1, 2], [2, 0], [0, 3], [1, 3], [2, 3]] {
                let mut l = [0.0; 4];
                l[e2[0]] = 0.5;
                l[e2[1]] = 0.5;
                pts.push(l);
            }
            pts.push([0.25; 4]);
            for l in &pts {
                st.min_det = st.min_det.min(tet10_jac(&p, *l) / (6.0 * v));
            }
            // 4-point Gauss rule (exact for the quadratic det J of a Tet10)
            let (a, b) = (0.5854101966249685, 0.1381966011250105);
            for k in 0..4 {
                let mut l = [b; 4];
                l[k] = a;
                st.vol += tet10_jac(&p, l) / 24.0;
            }
        } else {
            st.min_det = st.min_det.min(1.0);
            st.vol += v;
        }
    }
    st
}

/// Largest distance of a boundary node from the surface (`surf` gives the distance of a point
/// to each surface of the solid; the node must be on one of them).
fn max_off(m: &fe::Mesh, surf: &dyn Fn([f64; 3]) -> Vec<f64>) -> f64 {
    m.nodes
        .iter()
        .zip(&m.boundary)
        .filter(|(_, b)| **b)
        .map(|(x, _)| surf(*x).into_iter().map(f64::abs).fold(f64::INFINITY, f64::min))
        .fold(0.0, f64::max)
}

/// Boundary faces across a sharp edge: their corners do not all lie on one surface, and at some
/// corner the face is more than 20° off every surface through it (a face across the tangent
/// junction of a round and a plane is not across a sharp edge).
fn spanning(m: &fe::Mesh, surf: &dyn Fn([f64; 3]) -> Vec<f64>, tol: f64) -> usize {
    let normal = |x: [f64; 3], s: usize| {
        let e = 1e-7;
        let g: Vec<f64> = (0..3)
            .map(|k| {
                let (mut a, mut b) = (x, x);
                a[k] += e;
                b[k] -= e;
                (surf(a)[s] - surf(b)[s]) / (2.0 * e)
            })
            .collect();
        let n = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
        [g[0] / n, g[1] / n, g[2] / n]
    };
    m.bfaces
        .iter()
        .filter(|f| {
            let x: Vec<[f64; 3]> = f.nodes[..3].iter().map(|i| m.nodes[*i as usize]).collect();
            let d: Vec<Vec<f64>> = x.iter().map(|p| surf(*p)).collect();
            if (0..d[0].len()).any(|s| d.iter().all(|di| di[s].abs() < tol)) {
                return false;
            }
            let (u, v) = (
                [x[1][0] - x[0][0], x[1][1] - x[0][1], x[1][2] - x[0][2]],
                [x[2][0] - x[0][0], x[2][1] - x[0][1], x[2][2] - x[0][2]],
            );
            let c = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
            let cn = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();
            (0..3).any(|i| {
                !(0..d[i].len()).filter(|s| d[i][*s].abs() < tol).any(|s| {
                    let n = normal(x[i], s);
                    ((c[0] * n[0] + c[1] * n[1] + c[2] * n[2]) / cn).abs() > 20f64.to_radians().cos()
                })
            })
        })
        .count()
}

fn check(name: &str, p: &FePart, mp: MeshParams, surf: &dyn Fn([f64; 3]) -> Vec<f64>, exact_vol: f64, vol_tol: f64) {
    let t = Instant::now();
    let m = fe::mesh(p, &mp).unwrap();
    let st = stats(&m);
    let off = max_off(&m, surf);
    let span = spanning(&m, surf, 1e-9);
    let vol = if mp.shape == ElemShape::Tet10 { st.vol } else { st.vol_lin };
    println!(
        "{name}: {} in {:?}; boundary nodes off the surface ≤ {off:.2e} m, {span} of {} faces span an edge, volume {:+.3} % (corner tets {:+.3} %), min quality {:.3}, min det J/6V {:.3}",
        m.stats(),
        t.elapsed(),
        m.bfaces.len(),
        100.0 * (vol - exact_vol) / exact_vol,
        100.0 * (st.vol_lin - exact_vol) / exact_vol,
        st.min_q,
        st.min_det
    );
    assert!(off < 1e-9, "{name}: boundary node {off:.3e} m off the surface");
    assert_eq!(span, 0, "{name}: boundary faces across a sharp edge");
    assert!(st.min_q > 0.1, "{name}: sliver, quality {:.4}", st.min_q);
    assert!(st.min_det > 0.05, "{name}: distorted quadratic element, det J/6V = {:.4}", st.min_det);
    assert!(rel(vol, exact_vol) < vol_tol, "{name}: volume {vol:.6e} vs {exact_vol:.6e}");
}

#[test]
fn tet_mesh_curved_boundary_on_surface() {
    // plate 0.2 × 0.1 × 0.04 with a through hole r = 0.03 (hole axis z)
    let (r, t) = (0.03, 0.04);
    let plate = part(
        PartDim::Solid,
        vec![
            u(Shape::Box { center: [0.0; 3], size: [0.2, 0.1, t], rot: [0.0; 3] }),
            s(Shape::Cylinder { a: [0.0, 0.0, -0.05], b: [0.0, 0.0, 0.05], r }),
        ],
    );
    let plate_s = |x: [f64; 3]| {
        vec![(x[0] * x[0] + x[1] * x[1]).sqrt() - r, x[0].abs() - 0.1, x[1].abs() - 0.05, x[2].abs() - t / 2.0]
    };
    let plate_v = 0.2 * 0.1 * t - PI * r * r * t;
    for (shape, size, min, tol) in [
        (ElemShape::Tet4, 0.01, 0.01, 0.004),
        (ElemShape::Tet4, 0.012, 0.004, 0.002),
        (ElemShape::Tet10, 0.01, 0.005, 1e-4),
    ] {
        check(
            &format!("plate with hole {shape:?} h {size} min {min}"),
            &plate,
            MeshParams { shape, size, min_size: min, growth: 1.4 },
            &plate_s,
            plate_v,
            tol,
        );
    }
    // sphere r = 0.1
    let sph = part(PartDim::Solid, vec![u(Shape::Sphere { center: [0.01, -0.02, 0.003], r: 0.1 })]);
    let sph_s =
        |x: [f64; 3]| vec![((x[0] - 0.01).powi(2) + (x[1] + 0.02).powi(2) + (x[2] - 0.003).powi(2)).sqrt() - 0.1];
    let sph_v = 4.0 / 3.0 * PI * 1e-3;
    check(
        "sphere Tet10 h 0.03",
        &sph,
        MeshParams { shape: ElemShape::Tet10, size: 0.03, min_size: 0.03, growth: 1.3 },
        &sph_s,
        sph_v,
        2e-3,
    );
    check(
        "sphere Tet4 h 0.02",
        &sph,
        MeshParams { shape: ElemShape::Tet4, size: 0.02, min_size: 0.02, growth: 1.3 },
        &sph_s,
        sph_v,
        0.02,
    );
    // block with a spherical pocket on its top face and a rounded (cylindrical) edge: the box
    // edge x = 0.1, z = 0.05 is cut away and replaced by a quarter cylinder r = 0.02
    let (rc, rs) = (0.02, 0.035);
    let blk = part(
        PartDim::Solid,
        vec![
            u(Shape::Box { center: [0.0, 0.0, 0.0], size: [0.2, 0.12, 0.1], rot: [0.0; 3] }),
            s(Shape::Box { center: [0.1, 0.0, 0.05], size: [2.0 * rc, 0.2, 2.0 * rc], rot: [0.0; 3] }),
            u(Shape::Cylinder { a: [0.1 - rc, -0.06, 0.05 - rc], b: [0.1 - rc, 0.06, 0.05 - rc], r: rc }),
            s(Shape::Sphere { center: [-0.03, 0.0, 0.05], r: rs }),
        ],
    );
    let blk_s = |x: [f64; 3]| {
        vec![
            x[0].abs() - 0.1,
            x[1].abs() - 0.06,
            x[2].abs() - 0.05,
            ((x[0] - (0.1 - rc)).powi(2) + (x[2] - (0.05 - rc)).powi(2)).sqrt() - rc,
            ((x[0] + 0.03).powi(2) + x[1] * x[1] + (x[2] - 0.05).powi(2)).sqrt() - rs,
        ]
    };
    let blk_v = 0.2 * 0.12 * 0.1 - (rc * rc - PI * rc * rc / 4.0) * 0.12 - 2.0 / 3.0 * PI * rs.powi(3);
    check(
        "block with pocket and round Tet10",
        &blk,
        MeshParams { shape: ElemShape::Tet10, size: 0.012, min_size: 0.006, growth: 1.4 },
        &blk_s,
        blk_v,
        1e-3,
    );
}
