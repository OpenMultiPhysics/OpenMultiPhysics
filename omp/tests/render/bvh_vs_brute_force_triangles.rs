//! BVH correctness: closest hits of the flattened BVH traversal against the brute-force loop over
//! all triangles, and both against an independent `f64` Moller-Trumbore intersection, on 1000 random triangles and 10 000
//! random rays (no graphics adapter needed).
//!
//! * BVH vs brute force: same hit / miss, same triangle (original index through `FlatBvh::order`), and t within 1e-5
//!   relative. Both use the same `f32` watertight test, so they are expected to agree to the last bit; a
//!   difference means the traversal skipped a box, visited a primitive in the wrong order or lost a primitive. Equal
//!   distances of two triangles (a tie) would make the index ambiguous; in a soup of independent random triangles that has
//!   probability zero, and a tie is accepted only when both distances are equal.
//! * Brute force vs `f64` truth: for rays that are not ambiguous in `f64` (no triangle crossed within 1e-4 of an edge in
//!   barycentric terms, no grazing incidence below cos = 0.05, no second hit within 1e-5 relative of the first) the closest
//!   triangle must be the same and t must agree to 2e-5 relative to max(t, 1). The `f32` position error of a hit point is
//!   ~6e-8 times the coordinates (up to ~3), an absolute error that enters t divided by the cosine of the incidence, so at
//!   cos >= 0.05 about 4e-6 (relative to t only for t of order 1: a hit at t = 1e-3 has the same absolute error); the bound
//!   is 5x that (the GPU check of `omp-cli render-check` finds at most 9.5e-6 for 20 000 rays including grazing ones).
//!
//! Rays: origins in [-1.5, 1.5]^3, uniform directions, plus 300 axis-aligned directions (exact zeros in the direction
//! exercise the slab test of the traversal and the permutation of the watertight test).

use crate::util::*;
use omp::render::accel::reference::{brute_force_triangles, traverse_triangles};
use omp::render::accel::{BuildQuality, GpuTriangle, build_triangle_bvh};

/// Moller-Trumbore in f64: (t, b1, b2, |cos|) of the intersection with the plane at t > 0, if the ray is not parallel.
fn mt64(o: V3, d: V3, tri: &GpuTriangle) -> Option<(f64, f64, f64, f64)> {
    let (v0, v1, v2) = (to_f64(tri.v0), to_f64(tri.v1), to_f64(tri.v2));
    let (e1, e2) = (sub3(v1, v0), sub3(v2, v0));
    let p = cross3(d, e2);
    let det = dot3(e1, p);
    let n = len3(cross3(e1, e2));
    if det.abs() < 1e-14 || n < 1e-14 {
        return None;
    }
    let s = sub3(o, v0);
    let u = dot3(s, p) / det;
    let q = cross3(s, e1);
    let v = dot3(d, q) / det;
    let t = dot3(e2, q) / det;
    (t > 0.0).then_some((t, u, v, det.abs() / n))
}

#[test]
fn bvh_traversal_matches_brute_force_and_f64_truth() {
    let mut rng = Rng::new(2024);
    let tris = triangle_soup(&mut rng, 1000);
    let positions: Vec<[f32; 3]> = tris.iter().flat_map(|t| [t.v0, t.v1, t.v2]).collect();
    let indices: Vec<[u32; 3]> = (0..tris.len() as u32).map(|i| [3 * i, 3 * i + 1, 3 * i + 2]).collect();
    let tb = build_triangle_bvh(&positions, &indices, BuildQuality::Medium);
    assert_eq!(tb.tris.len(), tris.len(), "no triangle may be dropped");

    let mut rays: Vec<(V3, V3)> =
        (0..10_000).map(|_| ([rng.range(-1.5, 1.5), rng.range(-1.5, 1.5), rng.range(-1.5, 1.5)], rng.unit())).collect();
    for k in 0..300 {
        let mut d = [0.0; 3];
        d[k % 3] = if k % 2 == 0 { 1.0 } else { -1.0 };
        rays.push(([rng.range(-1.5, 1.5), rng.range(-1.5, 1.5), rng.range(-1.5, 1.5)], d));
    }

    let (mut hits, mut compared, mut skipped, mut ties) = (0usize, 0usize, 0usize, 0usize);
    let mut max_rel_bvh = 0f64;
    let mut max_rel_truth = 0f64;
    for (o, d) in &rays {
        let (of, df) = (to_f32(*o), to_f32(*d));
        let bf = brute_force_triangles(&tris, of, df, 0.0, 1e30);
        let bv = traverse_triangles(&tb.bvh, &tb.tris, of, df, 0.0, 1e30);
        match (bf, bv) {
            (None, None) => {}
            (Some(a), Some(b)) => {
                hits += 1;
                let id_bvh = tb.bvh.order[b.prim as usize];
                let tr = rel(b.t as f64, a.t as f64);
                max_rel_bvh = max_rel_bvh.max(tr);
                assert!(tr <= 1e-5, "ray {o:?} {d:?}: BVH t = {} vs brute force t = {}", b.t, a.t);
                if id_bvh != a.prim {
                    assert!(
                        b.t == a.t,
                        "ray {o:?} {d:?}: BVH hit triangle {id_bvh}, brute force {} (distances {} and {} are not a tie)",
                        a.prim,
                        b.t,
                        a.t
                    );
                    ties += 1;
                }
            }
            (a, b) => panic!("ray {o:?} {d:?}: hit / miss disagree, brute force {a:?}, BVH {b:?}"),
        }

        // f64 truth: closest crossing and whether anything makes the ray ambiguous
        let mut best: Option<(f64, usize)> = None;
        let mut second = f64::INFINITY;
        let mut ambiguous = false;
        for (i, t) in tris.iter().enumerate() {
            if let Some((tt, u, v, cos)) = mt64(*o, *d, t) {
                let edge = u.min(v).min(1.0 - u - v);
                if edge < -1e-4 {
                    continue;
                }
                if edge < 1e-4 || cos < 0.05 {
                    ambiguous = true;
                }
                match best {
                    Some((bt, _)) if tt >= bt => second = second.min(tt),
                    Some((bt, _)) => {
                        second = bt;
                        best = Some((tt, i));
                    }
                    None => best = Some((tt, i)),
                }
            }
        }
        if let Some((bt, _)) = best {
            if second < bt * (1.0 + 1e-5) {
                ambiguous = true;
            }
        }
        if ambiguous {
            skipped += 1;
            continue;
        }
        compared += 1;
        match (best, bf) {
            (None, None) => {}
            (Some((t, i)), Some(a)) => {
                assert_eq!(a.prim as usize, i, "ray {o:?} {d:?}: closest triangle {} vs f64 truth {i}", a.prim);
                // the f32 error is absolute (scene coordinates of order 1): scale by max(t, 1)
                let e = (a.t as f64 - t).abs() / t.max(1.0);
                max_rel_truth = max_rel_truth.max(e);
                assert!(e < 2e-5, "ray {o:?} {d:?}: t = {} vs f64 truth {t} (error {e:e} relative to max(t, 1))", a.t);
            }
            (t, a) => panic!("ray {o:?} {d:?}: f32 brute force {a:?} vs f64 truth {t:?}"),
        }
    }
    eprintln!(
        "rays {}, hits {hits}, compared with f64 {compared}, ambiguous {skipped}, ties {ties}, max rel t BVH/brute {max_rel_bvh:e}, brute/f64 {max_rel_truth:e}",
        rays.len()
    );
    assert!(
        hits as f64 > 0.2 * rays.len() as f64,
        "only {hits} of {} rays hit: the scene is too sparse to test anything",
        rays.len()
    );
    assert!(compared as f64 > 0.5 * rays.len() as f64, "only {compared} rays compared with the f64 truth");
}
