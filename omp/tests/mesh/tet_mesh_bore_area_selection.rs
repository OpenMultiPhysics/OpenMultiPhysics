//! Mesher and selection check: a painted area on a curved face selects exactly the boundary
//! faces of that face. Quarter of a thick ring (bore ri = 0.05, outer ro = 0.1, length 0.03,
//! symmetry cuts x = 0 and y = 0), linear and quadratic tetrahedra at three sizes; the bore is
//! painted with brush points on r = ri (the full circle: points beyond the quarter are not on the
//! part and must not count) with brushes of 0.2, 1 and 2 element sizes. Selection is by surface
//! patch: every bore face is selected and no other face, however wide the brush; the area nodes
//! are the nodes of those faces. The vector area of the selection (which sets the pressure
//! resultant) is ri·l along x and y exactly; the curved (Tet10) bore area is π/2·ri·l within
//! 1e-5 and the flat (corner) area converges to it. (The axial component of the vector area is not
//! zero exactly: the polygons of the two end edges differ, by O(h²).)

use crate::common::*;
use std::f64::consts::{FRAC_PI_2, TAU};

#[test]
fn tet_mesh_bore_area_selection() {
    let (ri, ro, l) = (0.05f64, 0.1f64, 0.03f64);
    let ring = part(
        PartDim::Solid,
        vec![
            u(Shape::Cylinder { a: [0.0; 3], b: [0.0, 0.0, l], r: ro }),
            s(Shape::Cylinder { a: [0.0, 0.0, -0.01], b: [0.0, 0.0, l + 0.01], r: ri }),
            s(Shape::Box { center: [-0.5, 0.0, l / 2.0], size: [1.0, 2.0, 1.0], rot: [0.0; 3] }),
            s(Shape::Box { center: [0.0, -0.5, l / 2.0], size: [2.0, 1.0, 1.0], rot: [0.0; 3] }),
        ],
    );
    let pts: Vec<[f64; 3]> = (0..=60)
        .flat_map(|j| {
            (0..360).map(move |k| {
                let t = TAU * k as f64 / 360.0;
                [ri * t.cos(), ri * t.sin(), l * j as f64 / 60.0]
            })
        })
        .collect();
    let bore = |r: f64| fe::Area {
        name: "bore".into(),
        sel: vec![fe::Selector::Paint { pts: pts.clone(), radius: r }],
        surface_only: true,
    };
    let exact = FRAC_PI_2 * ri * l;
    for shape in [ElemShape::Tet10, ElemShape::Tet4] {
        let mut last_flat = f64::INFINITY;
        for h in [0.0075, 0.005, 0.0035] {
            let m = fe::mesh(&ring, &MeshParams { shape, size: h, min_size: h, growth: 1.3 }).unwrap();
            let on_bore = |i: u32| {
                let x = m.nodes[i as usize];
                ((x[0] * x[0] + x[1] * x[1]).sqrt() - ri).abs() < 1e-9
            };
            let all_bore = m.bfaces.iter().filter(|f| f.nodes[..3].iter().all(|n| on_bore(*n))).count();
            for brush in [0.2, 1.0, 2.0] {
                let (nodes, fs) = m.select_area(&bore(brush * h), PartDim::Solid);
                let sel: Vec<&fe::BFace> = fs.iter().map(|i| &m.bfaces[*i]).collect();
                let wrong = sel.iter().filter(|f| !f.nodes.iter().all(|n| on_bore(*n))).count();
                let wrong_nodes = nodes.iter().filter(|n| !on_bore(**n)).count();
                // flat (corner) vector area and area; curved area of the 6-node faces (7-point rule)
                let mut va = [0.0; 3];
                let (mut area, mut flat) = (0.0, 0.0);
                for f in &sel {
                    let a = m.facet_area(f);
                    for k in 0..3 {
                        va[k] += a[k];
                    }
                    flat += (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
                    if shape == ElemShape::Tet10 {
                        area += curved_area(&m, f);
                    }
                }
                println!(
                    "{shape:?} h {h} brush {brush}·h: {all_bore} bore faces, {} selected ({wrong} faces, {wrong_nodes} nodes not on the bore); vector area x {:.6e} (−ri·l {:.6e}); flat area {:+.4} %, curved area {:+.6} %",
                    sel.len(),
                    va[0],
                    -ri * l,
                    100.0 * (flat / exact - 1.0),
                    100.0 * (area / exact - 1.0)
                );
                assert_eq!(wrong, 0, "{shape:?} h {h} brush {brush}: faces off the bore selected");
                assert_eq!(wrong_nodes, 0, "{shape:?} h {h} brush {brush}: nodes off the bore selected");
                assert_eq!(sel.len(), all_bore, "{shape:?} h {h} brush {brush}: bore faces missed");
                assert!(
                    rel(-va[0], ri * l) < 1e-9 && rel(-va[1], ri * l) < 1e-9 && va[2].abs() < 2e-3 * ri * l,
                    "{shape:?} h {h}: vector area {va:?}"
                );
                if shape == ElemShape::Tet10 {
                    assert_rel_below(area, exact, 1e-5, &format!("h {h}: curved bore area"));
                }
                if brush == 1.0 {
                    assert_rel_below(
                        flat,
                        exact,
                        last_flat,
                        &format!("{shape:?} h {h}: flat bore area does not converge"),
                    );
                    last_flat = rel(flat, exact);
                }
            }
        }
    }
}

/// Area of a 6-node triangle (corners, mid-edges 01 12 20) by a 7-point rule.
fn curved_area(m: &fe::Mesh, f: &fe::BFace) -> f64 {
    let x: Vec<[f64; 3]> = f.nodes.iter().map(|i| m.nodes[*i as usize]).collect();
    // mid-edge nodes of a Tet10 face come in the element's mid-edge order; find which corner
    // pair each one joins (the node nearest the midpoint of the chord)
    let pair = |a: usize, b: usize| -> usize {
        let c = [(x[a][0] + x[b][0]) / 2.0, (x[a][1] + x[b][1]) / 2.0, (x[a][2] + x[b][2]) / 2.0];
        (3..6).min_by(|i, j| d2(x[*i], c).partial_cmp(&d2(x[*j], c)).unwrap()).unwrap()
    };
    let (m01, m12, m20) = (pair(0, 1), pair(1, 2), pair(2, 0));
    let pts = [(1.0 / 3.0, 1.0 / 3.0, 0.225)];
    let (a1, b1) = (0.059715871789770, 0.470142064105115);
    let (a2, b2) = (0.797426985353087, 0.101286507323456);
    let (w1, w2) = (0.132394152788506, 0.125939180544827);
    let mut rule: Vec<(f64, f64, f64)> = pts.to_vec();
    for (a, b, w) in [(a1, b1, w1), (a2, b2, w2)] {
        rule.push((a, b, w));
        rule.push((b, a, w));
        rule.push((b, b, w));
    }
    let mut s = 0.0;
    for (u, v, w) in rule {
        let l0 = 1.0 - u - v;
        // dN/du, dN/dv for corners 0 (l0), 1 (u), 2 (v) and mids 01, 12, 20
        let du = [-(4.0 * l0 - 1.0), 4.0 * u - 1.0, 0.0, 4.0 * (l0 - u), 4.0 * v, -4.0 * v];
        let dv = [-(4.0 * l0 - 1.0), 0.0, 4.0 * v - 1.0, -4.0 * u, 4.0 * u, 4.0 * (l0 - v)];
        let idx = [0, 1, 2, m01, m12, m20];
        let mut tu = [0.0; 3];
        let mut tv = [0.0; 3];
        for k in 0..6 {
            for c in 0..3 {
                tu[c] += du[k] * x[idx[k]][c];
                tv[c] += dv[k] * x[idx[k]][c];
            }
        }
        let n = [tu[1] * tv[2] - tu[2] * tv[1], tu[2] * tv[0] - tu[0] * tv[2], tu[0] * tv[1] - tu[1] * tv[0]];
        s += w * 0.5 * (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    }
    s
}

fn d2(a: [f64; 3], b: [f64; 3]) -> f64 {
    (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)
}
