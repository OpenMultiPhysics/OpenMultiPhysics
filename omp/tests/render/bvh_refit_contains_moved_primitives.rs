//! `FlatBvh::refit`: after the primitives move, the refitted boxes bound the moved primitives and the tree keeps its shape.
//! Reference: the bound of a node is the union of the bounds of what it holds, so after translating every sphere by
//! (0.5, -0.25, 0.125) the root box is the union of the moved sphere bounds (centre -+ radius, evaluated here; 1e-6 absolute,
//! the f32 round-off of coordinates of order 1), every leaf contains its moved primitives and every node its children. The node topology (child indices, leaf ranges, primitive order) is unchanged.
//! A second refit with a non-uniform scaling (x2 along z) is checked for containment alone.

use crate::util::*;
use omp::render::accel::{BuildQuality, GpuSphere, Primitive, build_sphere_bvh};

fn moved(s: &[GpuSphere], f: impl Fn([f32; 3]) -> [f32; 3]) -> Vec<GpuSphere> {
    s.iter().map(|p| GpuSphere { center: f(p.center), radius: p.radius }).collect()
}

fn assert_bounded(label: &str, bvh: &omp::render::accel::FlatBvh, leaf_order: &[GpuSphere]) {
    for (i, n) in bvh.nodes.iter().enumerate() {
        let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
        if n.b != 0 {
            for s in n.a..n.a + n.b {
                let (a, b) = leaf_order[s as usize].bounds();
                for k in 0..3 {
                    lo[k] = lo[k].min(a[k]);
                    hi[k] = hi[k].max(b[k]);
                }
            }
        } else {
            for c in [i + 1, n.a as usize] {
                for k in 0..3 {
                    lo[k] = lo[k].min(bvh.nodes[c].bmin[k]);
                    hi[k] = hi[k].max(bvh.nodes[c].bmax[k]);
                }
            }
        }
        assert!(
            (0..3).all(|k| n.bmin[k] <= lo[k] && hi[k] <= n.bmax[k]),
            "{label}: node {i} {:?}..{:?} does not bound its contents {lo:?}..{hi:?}",
            n.bmin,
            n.bmax
        );
    }
}

#[test]
fn refit_bounds_the_moved_primitives() {
    let mut rng = Rng::new(5);
    let spheres = random_spheres(&mut rng, 800);
    let (mut bvh, leaf) = build_sphere_bvh(&spheres, BuildQuality::Medium);
    assert_bounded("built", &bvh, &leaf);
    let (topology_a, order) = (bvh.nodes.iter().map(|n| (n.a, n.b)).collect::<Vec<_>>(), bvh.order.clone());

    let shift = [0.5f32, -0.25, 0.125];
    let leaf1 = moved(&leaf, |c| [c[0] + shift[0], c[1] + shift[1], c[2] + shift[2]]);
    bvh.refit(|slot| leaf1[slot].bounds());
    assert_bounded("translated", &bvh, &leaf1);
    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    for s in &leaf1 {
        for k in 0..3 {
            lo[k] = lo[k].min(s.center[k] - s.radius);
            hi[k] = hi[k].max(s.center[k] + s.radius);
        }
    }
    for k in 0..3 {
        assert!(
            (bvh.nodes[0].bmin[k] - lo[k]).abs() < 1e-6 && (bvh.nodes[0].bmax[k] - hi[k]).abs() < 1e-6,
            "root box after translation {:?} {:?} vs the union of the moved spheres {lo:?} {hi:?}",
            bvh.nodes[0].bmin,
            bvh.nodes[0].bmax
        );
    }
    assert_eq!(bvh.nodes.iter().map(|n| (n.a, n.b)).collect::<Vec<_>>(), topology_a, "refit changed the topology");
    assert_eq!(bvh.order, order, "refit changed the primitive order");

    let leaf2 = moved(&leaf1, |c| [c[0], c[1], 2.0 * c[2]]);
    bvh.refit(|slot| leaf2[slot].bounds());
    assert_bounded("scaled", &bvh, &leaf2);
    assert_eq!(bvh.stats.nodes, bvh.nodes.len());
}
