//! Rivara longest-edge refinement with ZZ / Kelly indicators on the L-shaped domain.
//!
//! The Laplace solution u = r^(2/3) sin(2 theta / 3) (theta from the +x axis through the domain
//! of opening angle 3 pi / 2, zero on the two edges of the re-entrant corner) has the gradient
//! |grad u| = (2/3) r^(-1/3): not in H^2, so uniform refinement converges in the energy norm only
//! like h^(2/3) = N^(-1/3), while adaptive refinement towards the corner recovers N^(-1/2).
//! The refinement must stay conforming (no hanging nodes), the area is preserved, and the
//! smallest angle of the refined triangulation is at least half the smallest angle of the initial
//! one (Rosenberg and Stenger: 45 deg / 2 = 22.5 deg for right isosceles triangles).

use crate::common::*;
use omp::fe::amr::{
    adapt_zz, dorfler_mark, hanging_nodes, kelly_indicator, longest_edges, p1_poisson, refine_marked, refine_to_size,
    simplex_grads, zz_indicator,
};
use omp::fe::quality::mesh_elem_qualities;

fn close(a: f64, b: f64, tol: f64, what: &str) {
    assert!((a - b).abs() <= tol, "{what}: {a} vs {b}");
}

/// L-shaped triangle mesh: the square [-1,1]^2 without the quadrant x > 0, y < 0, lattice spacing 1/n.
fn l_mesh(n: usize) -> fe::Mesh {
    let m = 2 * n;
    let id = |i: usize, j: usize| j * (m + 1) + i;
    let mut elems: Vec<Vec<u32>> = vec![];
    for j in 0..m {
        for i in 0..m {
            // cell centre (i + .5, j + .5) / n - 1
            let cx = (i as f64 + 0.5) / n as f64 - 1.0;
            let cy = (j as f64 + 0.5) / n as f64 - 1.0;
            if cx > 0.0 && cy < 0.0 {
                continue;
            }
            let (a, b, c, d) = (id(i, j) as u32, id(i + 1, j) as u32, id(i + 1, j + 1) as u32, id(i, j + 1) as u32);
            elems.push(vec![a, b, c]);
            elems.push(vec![a, c, d]);
        }
    }
    let nodes: Vec<[f64; 3]> = (0..=m)
        .flat_map(|j| (0..=m).map(move |i| [i as f64 / n as f64 - 1.0, j as f64 / n as f64 - 1.0, 0.0]))
        .collect();
    let mut mesh = fe::Mesh { nodes, elems, shape: ElemShape::Tri3, ..Default::default() };
    mesh.compact();
    mesh.finalize();
    mesh
}

/// Exact solution r^(2/3) sin(2 theta / 3), theta in [0, 2 pi).
fn exact(p: [f64; 3]) -> f64 {
    let r = (p[0] * p[0] + p[1] * p[1]).sqrt();
    let mut th = p[1].atan2(p[0]);
    if th < 0.0 {
        th += 2.0 * std::f64::consts::PI;
    }
    r.powf(2.0 / 3.0) * (2.0 * th / 3.0).sin()
}

/// Exact gradient (2/3) r^(-1/3) (sin(a) e_r + cos(a) e_theta) with a = 2 theta / 3, in Cartesian components.
fn exact_grad(p: [f64; 3]) -> [f64; 2] {
    let r = (p[0] * p[0] + p[1] * p[1]).sqrt().max(1e-300);
    let mut th = p[1].atan2(p[0]);
    if th < 0.0 {
        th += 2.0 * std::f64::consts::PI;
    }
    let a = 2.0 * th / 3.0;
    let s = 2.0 / 3.0 * r.powf(-1.0 / 3.0);
    let (er, et) = ([p[0] / r, p[1] / r], [-p[1] / r, p[0] / r]);
    [s * (a.sin() * er[0] + a.cos() * et[0]), s * (a.sin() * er[1] + a.cos() * et[1])]
}

fn centroid(m: &fe::Mesh, e: &[u32]) -> [f64; 3] {
    let mut c = [0.0; 3];
    for k in e {
        for d in 0..3 {
            c[d] += m.nodes[*k as usize][d] / 3.0;
        }
    }
    c
}

/// |u - u_h|_H1 by centroid quadrature with the exact gradient.
fn h1_error(m: &fe::Mesh, u: &[f64]) -> f64 {
    let (grads, meas) = simplex_grads(m).unwrap();
    let mut s = 0.0;
    for (ei, e) in m.elems.iter().enumerate() {
        let mut g = [0.0; 3];
        for (k, gk) in e.iter().zip(&grads[ei]) {
            for d in 0..3 {
                g[d] += gk[d] * u[*k as usize];
            }
        }
        let ge = exact_grad(centroid(m, e));
        s += meas[ei] * ((g[0] - ge[0]).powi(2) + (g[1] - ge[1]).powi(2));
    }
    s.sqrt()
}

fn area(m: &fe::Mesh) -> f64 {
    simplex_grads(m).unwrap().1.iter().sum()
}

fn min_angle(m: &fe::Mesh) -> f64 {
    mesh_elem_qualities(m).unwrap().1.iter().map(|q| q.min_angle_deg).fold(f64::INFINITY, f64::min)
}

fn solve(m: &fe::Mesh) -> Vec<f64> {
    p1_poisson(m, &|_| 0.0, &|x| Some(exact(x))).unwrap()
}

#[test]
fn e7a_rivara_amr_converges_at_the_reentrant_corner() {
    let m0 = l_mesh(4);
    close(area(&m0), 3.0, 1e-12, "L area");
    assert_eq!(m0.elems.len(), 3 * 16 * 2);
    assert_eq!(hanging_nodes(&m0), 0);
    close(min_angle(&m0), 45.0, 1e-9, "initial min angle");

    // uniform refinement: mark everything, five rounds
    let mut uni = m0.clone();
    for _ in 0..5 {
        let all = vec![true; uni.elems.len()];
        refine_marked(&mut uni, &all, None).unwrap();
        assert_eq!(hanging_nodes(&uni), 0, "uniform refinement must stay conforming");
    }
    let n_uni = uni.elems.len();
    assert!(n_uni >= 48 * 16, "{n_uni}");
    let e_uni = h1_error(&uni, &solve(&uni));

    // adaptive: ZZ indicator, Doerfler marking theta = 0.5, until at least as many elements
    let mut ad = m0.clone();
    let mut steps = 0;
    while ad.elems.len() < n_uni && steps < 40 {
        let u = solve(&ad);
        let st = adapt_zz(&mut ad, &u, 0.5, None).unwrap();
        assert!(st.n_after > st.n_before);
        assert_eq!(hanging_nodes(&ad), 0, "adaptive refinement must stay conforming (step {steps})");
        steps += 1;
    }
    assert!(ad.elems.len() >= n_uni, "adaptive refinement did not grow ({} elements)", ad.elems.len());
    close(area(&ad), 3.0, 1e-10, "area is preserved");
    let (_, qs) = mesh_elem_qualities(&ad).unwrap();
    assert!(qs.iter().all(|q| q.measure > 0.0), "inverted triangle");
    assert!(min_angle(&ad) >= 22.5 - 1e-6, "Rosenberg-Stenger bound violated: {}", min_angle(&ad));
    assert!(min_angle(&uni) >= 22.5 - 1e-6);
    let e_ad = h1_error(&ad, &solve(&ad));
    println!(
        "L-shape: uniform {n_uni} elements error {e_uni:.4e}, adaptive {} elements error {e_ad:.4e}",
        ad.elems.len()
    );
    assert!(e_ad < 0.8 * e_uni, "adaptive error {e_ad} should be well below uniform {e_uni} at equal size");

    // the elements concentrate at the corner: near it they are much smaller than far from it
    let l = longest_edges(&ad);
    let near: f64 = ad
        .elems
        .iter()
        .zip(&l)
        .filter(|(e, _)| {
            let c = centroid(&ad, e);
            c[0].hypot(c[1]) < 0.1
        })
        .map(|(_, l)| *l)
        .fold(f64::INFINITY, f64::min);
    let far: f64 = ad
        .elems
        .iter()
        .zip(&l)
        .filter(|(e, _)| {
            let c = centroid(&ad, e);
            c[0].hypot(c[1]) > 0.7
        })
        .map(|(_, l)| *l)
        .fold(0.0, f64::max);
    assert!(near < 0.3 * far, "element size at the corner {near} vs far {far}");
}

#[test]
fn e7a_error_indicators_and_marking() {
    // linear field u = x + 2 y: zero indicators on a uniform mesh (gradient recovery is exact)
    let m = l_mesh(2);
    let u: Vec<f64> = m.nodes.iter().map(|p| p[0] + 2.0 * p[1]).collect();
    for v in zz_indicator(&m, &u).unwrap() {
        assert!(v < 1e-12, "ZZ indicator of a linear field: {v}");
    }
    for v in kelly_indicator(&m, &u).unwrap() {
        assert!(v < 1e-12, "Kelly indicator of a linear field: {v}");
    }
    // the singular solution: the largest indicators are at the corner for both estimators
    let u: Vec<f64> = m.nodes.iter().map(|p| exact(*p)).collect();
    for eta in [zz_indicator(&m, &u).unwrap(), kelly_indicator(&m, &u).unwrap()] {
        let k = (0..eta.len()).max_by(|a, b| eta[*a].partial_cmp(&eta[*b]).unwrap()).unwrap();
        let c = centroid(&m, &m.elems[k]);
        assert!(c[0].hypot(c[1]) < 0.8, "largest indicator at ({}, {})", c[0], c[1]);
    }
    // Doerfler marking: the fewest elements whose squares reach theta of the total (14.25)
    assert_eq!(dorfler_mark(&[3.0, 1.0, 2.0, 0.5], 0.6), vec![true, false, false, false]);
    assert_eq!(dorfler_mark(&[3.0, 1.0, 2.0, 0.5], 0.7), vec![true, false, true, false]);
    assert!(dorfler_mark(&[1.0, 1.0, 1.0], 1.0).iter().all(|b| *b));
}

#[test]
fn e7a_p1_reference_solver_is_exact_for_linear_solutions() {
    let m = l_mesh(3);
    let ex = |p: [f64; 3]| 1.0 + 2.0 * p[0] - p[1];
    let u = p1_poisson(&m, &|_| 0.0, &|x| Some(ex(x))).unwrap();
    for (p, v) in m.nodes.iter().zip(&u) {
        close(*v, ex(*p), 1e-8, "nodal value");
    }
}

#[test]
fn e7a_refine_to_size_and_tetrahedra() {
    // refinement towards a radial size field: the bound holds on every element afterwards
    let mut m = l_mesh(3);
    let h = |x: [f64; 3]| 0.04 + 0.3 * x[0].hypot(x[1]);
    let st = refine_to_size(&mut m, &h, 1.5, 40, None).unwrap();
    assert!(st.passes > 0 && st.n_after > st.n_before);
    assert_eq!(hanging_nodes(&m), 0);
    close(area(&m), 3.0, 1e-10, "area");
    let l = longest_edges(&m);
    for (e, l) in m.elems.iter().zip(&l) {
        assert!(*l <= 1.5 * h(centroid(&m, e)) + 1e-12, "element above the size field: {l}");
    }
    assert!(min_angle(&m) >= 22.5 - 1e-6, "min angle {}", min_angle(&m));

    // tetrahedra: refine the elements near a corner of a box, stay conforming and keep the volume
    let p = part(PartDim::Solid, vec![u(Shape::Box { center: [0.0; 3], size: [0.2, 0.2, 0.2], rot: [0.0; 3] })]);
    let mut t = (*fe::mesh(&p, &MeshParams { shape: ElemShape::Tet4, size: 0.1, min_size: 0.05, growth: 1.3 })
        .unwrap())
    .clone();
    let vol0: f64 = simplex_grads(&t).unwrap().1.iter().sum();
    close(vol0, 0.008, 1e-12, "box volume");
    for _ in 0..3 {
        let marked: Vec<bool> = t
            .elems
            .iter()
            .map(|e| {
                let c: Vec<f64> =
                    (0..3).map(|d| e.iter().map(|k| t.nodes[*k as usize][d]).sum::<f64>() / 4.0).collect();
                (c[0] + 0.1).hypot(c[1] + 0.1).hypot(c[2] + 0.1) < 0.12
            })
            .collect();
        let n = t.elems.len();
        let st = refine_marked(&mut t, &marked, None).unwrap();
        assert!(t.elems.len() > n && st.n_bisections > 0);
        assert_eq!(hanging_nodes(&t), 0, "tetrahedral refinement must stay conforming");
        let (g, meas) = simplex_grads(&t).unwrap();
        assert_eq!(g.len(), t.elems.len());
        assert!(meas.iter().all(|v| *v > 0.0), "inverted tetrahedron");
        close(meas.iter().sum::<f64>(), 0.008, 1e-12, "volume is preserved");
    }
}
