//! A closed triangle mesh must not leak: no ray that has to cross it may pass between triangles (a "crack / watertight" check). The mesh is an octasphere (the octahedron with its triangles split four times at the edge
//! midpoints, projected on the unit sphere): 2048 triangles, 1026 vertices, 3072 edges. Everything is built here, so the
//! test needs no adapter.
//!
//! Mesh checks (from the definitions): Euler characteristic V - E + F = 2; every edge borders exactly two triangles that run
//! along it in opposite directions (a consistently oriented closed surface); the area vectors sum to zero (a closed surface
//! has no net area vector, `|sum| < 1e-12`); the divergence-theorem volume `sum v0 . (v1 x v2) / 6` is that of the inscribed
//! polyhedron, 0.9941 of 4 pi / 3 (computed independently for level 4), so it must lie in [0.99, 1) of the sphere.
//!
//! Ray checks, with the BVH traversal and the brute-force loop of `accel::reference` (the watertight test of Woop et al.,
//! whose sign test is inclusive on edges):
//! * 20 000 random rays from inside the surface (|o| < 0.3, uniform directions) must all leave it: a hit with the exit point
//!   at a radius between the inradius of the polyhedron (the smallest plane distance of a face, 0.9961) and 1;
//! * a ray from an interior point to a vertex, and to an edge midpoint, ends exactly on an edge or a vertex shared by up to
//!   six triangles: it must hit, at t = |p - o| to 1e-5 relative (the f32 rounding of the unit direction moves the hit by
//!   ~1e-7 along the surface);
//! * a ray from 3 p to the vertex p with |p| = 1 enters at t = 2 (same tolerance).
//! The brute-force loop is run on every vertex and edge ray and on every 10th random ray (cost).

use crate::util::*;
use omp::render::accel::reference::{brute_force_triangles, traverse_triangles};
use omp::render::accel::{BuildQuality, GpuTriangle, TriBvh, build_triangle_bvh};
use std::collections::HashMap;

fn octasphere(level: u32) -> (Vec<V3>, Vec<[u32; 3]>) {
    let mut v: Vec<V3> =
        vec![[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]];
    let mut f: Vec<[u32; 3]> =
        vec![[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]];
    for _ in 0..level {
        let mut mid: HashMap<(u32, u32), u32> = HashMap::new();
        let mut midpoint = |a: u32, b: u32, v: &mut Vec<V3>| -> u32 {
            *mid.entry((a.min(b), a.max(b))).or_insert_with(|| {
                v.push(unit3(mul3(add3(v[a as usize], v[b as usize]), 0.5)));
                v.len() as u32 - 1
            })
        };
        let mut nf = Vec::with_capacity(4 * f.len());
        for [a, b, c] in f {
            let (ab, bc, ca) = (midpoint(a, b, &mut v), midpoint(b, c, &mut v), midpoint(c, a, &mut v));
            nf.extend([[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]);
        }
        f = nf;
    }
    // outward orientation of every face
    for t in f.iter_mut() {
        let (a, b, c) = (v[t[0] as usize], v[t[1] as usize], v[t[2] as usize]);
        if dot3(cross3(sub3(b, a), sub3(c, a)), add3(add3(a, b), c)) < 0.0 {
            t.swap(1, 2);
        }
    }
    (v, f)
}

fn closest(tb: &TriBvh, o: [f32; 3], d: [f32; 3]) -> Option<f32> {
    traverse_triangles(&tb.bvh, &tb.tris, o, d, 0.0, 1e30).map(|h| h.t)
}

#[test]
fn octasphere_is_closed_and_ray_tight() {
    let (verts, faces) = octasphere(4);
    let (nv, nf) = (verts.len(), faces.len());
    assert_eq!((nv, nf), (1026, 2048));

    // topology and closedness
    let mut edges: HashMap<(u32, u32), (u32, u32)> = HashMap::new(); // undirected edge -> (forward, backward) counts
    for t in &faces {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            let e = edges.entry((a.min(b), a.max(b))).or_default();
            if a < b {
                e.0 += 1;
            } else {
                e.1 += 1;
            }
        }
    }
    assert_eq!(edges.len(), 3072, "edge count");
    assert_eq!(nv as i64 - edges.len() as i64 + nf as i64, 2, "Euler characteristic");
    assert!(
        edges.values().all(|&c| c == (1, 1)),
        "an edge is not shared by exactly two triangles with opposite orientation"
    );
    let (mut net, mut vol, mut r_in) = ([0.0; 3], 0.0, f64::INFINITY);
    for t in &faces {
        let (a, b, c) = (verts[t[0] as usize], verts[t[1] as usize], verts[t[2] as usize]);
        let n = cross3(sub3(b, a), sub3(c, a));
        net = add3(net, mul3(n, 0.5));
        vol += dot3(a, cross3(b, c)) / 6.0;
        r_in = r_in.min(dot3(unit3(n), a).abs());
    }
    assert!(len3(net) < 1e-12, "the area vectors of a closed surface sum to zero, got {net:?}");
    let v_ratio = vol / (4.0 * std::f64::consts::PI / 3.0);
    assert!((0.99..1.0).contains(&v_ratio), "enclosed volume is {v_ratio} of the sphere");
    assert!((0.99..1.0).contains(&r_in), "inradius {r_in}");

    // f32 render-space mesh and its BVH (High quality: the tree most prone to a missed box)
    let pos: Vec<[f32; 3]> = verts.iter().map(|&p| to_f32(p)).collect();
    let tb = build_triangle_bvh(&pos, &faces, BuildQuality::High);
    let flat: Vec<GpuTriangle> = faces
        .iter()
        .map(|t| GpuTriangle {
            v0: pos[t[0] as usize],
            i0: t[0],
            v1: pos[t[1] as usize],
            i1: t[1],
            v2: pos[t[2] as usize],
            i2: t[2],
        })
        .collect();
    let both = |o: [f32; 3], d: [f32; 3], what: &str| -> f32 {
        let a = closest(&tb, o, d).unwrap_or_else(|| panic!("{what}: the BVH ray from {o:?} along {d:?} leaks"));
        let b = brute_force_triangles(&flat, o, d, 0.0, 1e30)
            .unwrap_or_else(|| panic!("{what}: the brute-force ray from {o:?} along {d:?} leaks"));
        assert!(rel(a as f64, b.t as f64) < 1e-5, "{what}: BVH t {a} vs brute force t {}", b.t);
        a
    };

    // random rays from inside
    let mut rng = Rng::new(31);
    for i in 0..20_000 {
        let o = to_f32(mul3(rng.unit(), 0.3 * rng.f().cbrt()));
        let d = to_f32(rng.unit());
        let t = if i % 10 == 0 {
            both(o, d, "interior ray")
        } else {
            closest(&tb, o, d).unwrap_or_else(|| panic!("interior ray from {o:?} along {d:?} leaks"))
        };
        let p = add3(to_f64(o), mul3(to_f64(d), t as f64));
        let r = len3(p);
        assert!(
            r >= r_in - 1e-5 && r <= 1.0 + 1e-5,
            "exit point of ray {i} at radius {r}, expected within [{r_in}, 1]"
        );
    }

    // rays that end on vertices and edges
    let mut keys: Vec<(u32, u32)> = edges.keys().copied().collect();
    keys.sort();
    let edge_pts: Vec<V3> =
        keys.iter().map(|&(a, b)| mul3(add3(to_f64(pos[a as usize]), to_f64(pos[b as usize])), 0.5)).collect();
    let check = |p: V3, o: V3, what: &str| {
        let (o32, p32) = (to_f32(o), p);
        let dir = unit3(sub3(p32, to_f64(o32)));
        let t = both(o32, to_f32(dir), what);
        let want = len3(sub3(p32, to_f64(o32)));
        assert!(rel(t as f64, want) < 1e-5, "{what}: t = {t}, the target is at {want}");
    };
    for &v in &verts {
        let p = to_f64(to_f32(v));
        check(p, [0.0; 3], "vertex from the center");
        check(p, mul3(rng.unit(), 0.3 * rng.f().cbrt()), "vertex from inside");
        check(p, mul3(p, 3.0), "vertex from outside");
    }
    for &m in &edge_pts {
        check(m, mul3(rng.unit(), 0.3 * rng.f().cbrt()), "edge midpoint from inside");
    }
}
