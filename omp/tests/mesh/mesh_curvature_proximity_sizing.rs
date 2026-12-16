//! Curvature, proximity and corner-singularity size fields.
//!
//! * A regular m-gon inscribed in a circle of radius R has R = l / (2 sin(pi/m)) at every vertex, so
//!   the curvature radius found from the turn angle is exactly R, and the curvature size R * dtheta
//!   with dtheta = 15 deg gives 360 / 15 = 24 elements around the circle.
//! * Two parallel walls at the gap d ask for d / n_gap.
//! * The re-entrant corner of an L-shape (interior angle 3 pi / 2) has the exponent mu = 2/3 and the
//!   grading exponent beta = 1 - mu/2 = 2/3 (size r^(2/3) towards the corner).

use crate::common::*;
use omp::fe::sizing::{BoundaryGeom, Singular, SizeField, SizingSpec, build_size_field, resample_curve};
use std::f64::consts::PI;

fn close(a: f64, b: f64, tol: f64, what: &str) {
    assert!((a - b).abs() <= tol, "{what}: {a} vs {b}");
}

fn polygon(m: usize, r: f64) -> Vec<[f64; 3]> {
    (0..m)
        .map(|i| [r * (2.0 * PI * i as f64 / m as f64).cos(), r * (2.0 * PI * i as f64 / m as f64).sin(), 0.0])
        .collect()
}

#[test]
fn e7a_curvature_radius_and_size_on_a_circle() {
    let (m, r) = (48usize, 0.5);
    let pts = polygon(m, r);
    let bg = BoundaryGeom::from_polyline(&pts, true);
    for (i, x) in bg.curvature_radii(60.0).iter().enumerate() {
        close(*x, r, 1e-12, &format!("curvature radius at vertex {i}"));
    }
    // a crease angle below the turn (7.5 deg) makes every vertex a sharp feature
    assert!(bg.curvature_radii(5.0).iter().all(|x| x.is_infinite()));
    // curvature size field: one element per 15 degrees
    let spec = SizingSpec { h_max: 1.0, curvature_angle_deg: 15.0, ..Default::default() };
    let field = build_size_field(&bg, &spec, 1.0);
    assert_eq!(field.n_sources(), m);
    let hc = r * 15f64.to_radians();
    close(field.eval(pts[0]), hc, 1e-12, "size on the circle");
    assert!(field.eval([0.0, 0.0, 0.0]) > field.eval(pts[0]), "the size grows away from the circle");
    assert!(field.eval([5.0, 0.0, 0.0]) <= 1.0 + 1e-12, "never above h_max");
    // nodes distributed on the closed curve: about arc / h segments (24 = 360 / 15)
    let mut ring = pts.clone();
    ring.push(pts[0]);
    let n = resample_curve(&ring, &|x| field.eval(x)).len() - 1;
    assert!((22..=25).contains(&n), "{n} segments around the circle, expected about 24");
    // constant size: ceil(L / h) equal segments
    let n_const = resample_curve(&ring, &|_| 0.1).len() - 1;
    let perimeter = 2.0 * m as f64 * r * (PI / m as f64).sin();
    assert_eq!(n_const, (perimeter / 0.1 - 1e-9).ceil() as usize);
}

#[test]
fn e7a_curvature_size_of_a_sphere_mesh() {
    let p = part(PartDim::Solid, vec![u(Shape::Sphere { center: [0.0; 3], r: 0.05 })]);
    let m = fe::mesh(&p, &MeshParams { shape: ElemShape::Tet4, size: 0.012, min_size: 0.012, growth: 1.3 }).unwrap();
    let bg = BoundaryGeom::from_mesh(&m).unwrap();
    let mut rs: Vec<f64> = bg.curvature_radii(60.0).into_iter().filter(|x| x.is_finite()).collect();
    assert!(rs.len() > 50, "{} nodes with a curvature radius", rs.len());
    rs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = rs[rs.len() / 2];
    assert!(median > 0.6 * 0.05 && median < 1.5 * 0.05, "median curvature radius {median} of a sphere of radius 0.05");
}

#[test]
fn e7a_proximity_size_between_parallel_walls() {
    // channel [0,1] x [0,0.1], vertices every 0.25 on the long sides (counter-clockwise)
    let mut pts = vec![];
    for i in 0..4 {
        pts.push([0.25 * i as f64, 0.0, 0.0]);
    }
    pts.push([1.0, 0.0, 0.0]);
    pts.push([1.0, 0.1, 0.0]);
    for i in (1..4).rev() {
        pts.push([0.25 * i as f64, 0.1, 0.0]);
    }
    pts.push([0.0, 0.1, 0.0]);
    let bg = BoundaryGeom::from_polyline(&pts, true);
    let gaps = bg.gaps(0.5);
    // the bottom vertex at x = 0.5 (index 2) and the top vertex at x = 0.5
    close(gaps[2], 0.1, 1e-12, "gap at the bottom wall");
    let top = pts.iter().position(|p| (p[0] - 0.5).abs() < 1e-12 && (p[1] - 0.1).abs() < 1e-12).unwrap();
    close(gaps[top], 0.1, 1e-12, "gap at the top wall");
    // three elements across the gap
    let spec = SizingSpec { h_max: 0.5, proximity_cells: 3.0, ..Default::default() };
    let f = build_size_field(&bg, &spec, 0.5);
    assert!(f.n_sources() >= 2);
    close(f.eval(pts[2]), 0.1 / 3.0, 1e-12, "size from the gap");
    // no source if the proximity switch is off
    assert_eq!(build_size_field(&bg, &SizingSpec { h_max: 0.5, ..Default::default() }, 0.5).n_sources(), 0);
}

#[test]
fn e7a_singular_corner_of_the_l_shape() {
    let l =
        vec![[-1.0, -1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]];
    let bg = BoundaryGeom::from_polyline(&l, true);
    let corners = bg.reentrant_corners(20.0);
    assert_eq!(corners.len(), 1, "{corners:?}");
    close(corners[0].0[0], 0.0, 1e-15, "corner x");
    close(corners[0].0[1], 0.0, 1e-15, "corner y");
    close(corners[0].1, 2.0 / 3.0, 1e-12, "exponent mu = pi / (3 pi / 2)");
    let spec = SizingSpec { h_max: 0.5, singular_corners: true, singular_h_tip: 0.01, ..Default::default() };
    let f = build_size_field(&bg, &spec, 0.5);
    assert_eq!(f.n_sources(), 1);
    // size at the corner = tip size; grows like r^(2/3): the ratio of the sizes at 8 r and r is 8^(2/3) = 4
    close(f.eval([0.0, 0.0, 0.0]), 0.01, 1e-12, "tip size");
    let l_ref = (2.0f64 * 2.0 + 2.0 * 2.0).sqrt();
    let h = |r: f64| f.eval([r, 0.0, 0.0]);
    let (r1, r2) = (0.02 * l_ref, 0.16 * l_ref);
    close(h(r1), 0.5 * 0.02f64.powf(2.0 / 3.0), 1e-9, "size at r1");
    close(h(r2) / h(r1), 4.0, 1e-9, "grading exponent beta = 2/3");
    // an explicit field and its combination of sources
    let mut g = SizeField::new(1.0, 1.3);
    g.add_point([0.0; 3], 0.1);
    g.add_singular(Singular { p: [1.0, 0.0, 0.0], beta: 0.5, h_tip: 0.05 });
    close(g.eval([0.0; 3]), 0.1, 1e-15, "point source");
    close(g.eval([0.0, 1.0, 0.0]), 0.1 + 0.3, 1e-12, "graded away from a point source");
    // a convex polygon has none
    assert!(BoundaryGeom::from_polyline(&polygon(8, 1.0), true).reentrant_corners(20.0).is_empty());
}
