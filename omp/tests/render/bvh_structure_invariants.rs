//! Structure of the flattened BVH (`accel::build_flat_bvh` and the typed builders), checked on triangles, spheres and
//! capsules, on tiny and degenerate inputs, against the layout in the module documentation of `accel.rs`:
//!
//! * `order` is a permutation of the primitives: each one sits in exactly one leaf slot (the leaf ranges tile `0..n`);
//! * depth-first layout: the left child of an interior node `i` is `i + 1`, the right child is `a > i + 1`, every node is
//!   reached exactly once from the root, and a binary tree with L leaves has 2 L - 1 nodes;
//! * leaves hold 1 to `MAX_LEAF_PRIMS` primitives; no leaf is deeper than `MAX_DEPTH` (the shader's stack) and
//!   `stats.max_depth` is that depth;
//! * each box contains the boxes of its children, and each leaf box contains the bounds of its primitives (exact `f32`
//!   comparison: the builder takes minima and maxima of the same numbers);
//! * the build is deterministic: the same input gives the same nodes and order.
//!
//! The degenerate inputs are 2000 coincident spheres (every split is a tie) and 60 spheres at x = 1.5^i with radius 0.1 x (a chain
//! whose natural tree can be deeper than the cap), plus 0, 1, 2 and 3 primitives.

use crate::util::*;
use omp::render::accel::{BuildQuality, FlatBvh, GpuSphere, MAX_DEPTH, MAX_LEAF_PRIMS, Primitive, build_flat_bvh};

fn contains(outer: ([f32; 3], [f32; 3]), inner: ([f32; 3], [f32; 3])) -> bool {
    (0..3).all(|k| outer.0[k] <= inner.0[k] && inner.1[k] <= outer.1[k])
}

fn check<P: Primitive>(label: &str, prims: &[P], bvh: &FlatBvh) {
    let n = prims.len();
    assert_eq!(bvh.order.len(), n, "{label}: order length");
    let mut placed = vec![false; n];
    for &o in &bvh.order {
        assert!((o as usize) < n && !placed[o as usize], "{label}: order is not a permutation (entry {o})");
        placed[o as usize] = true;
    }
    if n == 0 {
        assert!(bvh.nodes.is_empty(), "{label}: nodes of an empty input");
        return;
    }
    let (mut visited, mut slot_used) = (vec![false; bvh.nodes.len()], vec![false; n]);
    let (mut leaves, mut deepest) = (0usize, 0u32);
    let mut stack = vec![(0usize, 0u32)];
    while let Some((i, depth)) = stack.pop() {
        assert!(i < bvh.nodes.len() && !visited[i], "{label}: node {i} out of range or reached twice");
        visited[i] = true;
        let node = bvh.nodes[i];
        let boxn = (node.bmin, node.bmax);
        if node.b != 0 {
            leaves += 1;
            deepest = deepest.max(depth);
            assert!(node.b <= MAX_LEAF_PRIMS, "{label}: leaf {i} holds {} primitives (cap {MAX_LEAF_PRIMS})", node.b);
            for slot in node.a..node.a + node.b {
                let s = slot as usize;
                assert!(s < n && !slot_used[s], "{label}: leaf slot {s} out of range or used twice");
                slot_used[s] = true;
                assert!(
                    contains(boxn, prims[bvh.order[s] as usize].bounds()),
                    "{label}: leaf {i} does not contain primitive {}",
                    bvh.order[s]
                );
            }
        } else {
            let (l, r) = (i + 1, node.a as usize);
            assert!(r > l && r < bvh.nodes.len() && l < bvh.nodes.len(), "{label}: node {i} has children {l} and {r}");
            for c in [l, r] {
                assert!(
                    contains(boxn, (bvh.nodes[c].bmin, bvh.nodes[c].bmax)),
                    "{label}: node {i} does not contain its child {c}"
                );
                stack.push((c, depth + 1));
            }
        }
    }
    assert!(visited.iter().all(|&v| v), "{label}: unreachable nodes");
    assert!(slot_used.iter().all(|&v| v), "{label}: primitives outside every leaf");
    assert_eq!(bvh.nodes.len(), 2 * leaves - 1, "{label}: node count of a binary tree with {leaves} leaves");
    assert!(deepest <= MAX_DEPTH, "{label}: deepest leaf at {deepest} (cap {MAX_DEPTH})");
    assert_eq!(bvh.stats.max_depth, deepest, "{label}: stats.max_depth");
    assert_eq!(
        (bvh.stats.nodes, bvh.stats.leaves, bvh.stats.primitives),
        (bvh.nodes.len(), leaves, n),
        "{label}: stats counts"
    );
}

fn build_and_check<P: Primitive>(label: &str, prims: &[P]) {
    for quality in [BuildQuality::Fast, BuildQuality::Medium, BuildQuality::High] {
        let a = build_flat_bvh(prims, quality);
        check(&format!("{label} {quality:?}"), prims, &a);
        let b = build_flat_bvh(prims, quality);
        assert!(a.nodes == b.nodes && a.order == b.order, "{label} {quality:?}: the build is not deterministic");
    }
}

#[test]
fn bvh_structure_holds_for_all_primitive_kinds_and_degenerate_inputs() {
    let mut rng = Rng::new(99);
    build_and_check("triangles 1000", &triangle_soup(&mut rng, 1000));
    build_and_check("spheres 1000", &random_spheres(&mut rng, 1000));
    build_and_check("capsules 500", &random_capsules(&mut rng, 500));
    for n in [0usize, 1, 2, 3, 5] {
        build_and_check(&format!("spheres {n}"), &random_spheres(&mut rng, n));
    }
    let same = vec![GpuSphere { center: [0.5, -0.25, 0.125], radius: 0.05 }; 2000];
    build_and_check("coincident spheres", &same);
    let chain: Vec<GpuSphere> =
        (0..60).map(|i| GpuSphere { center: [1.5f32.powi(i), 0.0, 0.0], radius: 0.1 * 1.5f32.powi(i) }).collect();
    build_and_check("exponential chain", &chain);
}
