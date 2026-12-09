//! E7a: virtual topology. The six faces of a box 0.2 x 0.1 x 0.1 are six surface patches (areas
//! 0.01 for the two end faces and 0.02 for the other four). Merging by selectors relabels the patches
//! of the faces a selector group hits, merging small faces absorbs every patch below the minimum
//! area into the neighbour it shares the longest border with; the mesh itself does not change.

use crate::common::*;
use omp::fe::vtopo::{VtopoSpec, apply, merge_by_selectors, merge_small_patches, patch_graph};
use std::collections::BTreeSet;

fn boxed() -> fe::Mesh {
    let p = part(PartDim::Solid, vec![u(Shape::Box { center: [0.0; 3], size: [0.2, 0.1, 0.1], rot: [0.0; 3] })]);
    (*fe::mesh(&p, &MeshParams { shape: ElemShape::Tet4, size: 0.05, min_size: 0.05, growth: 1.3 }).unwrap()).clone()
}

fn n_patches(m: &fe::Mesh) -> usize {
    m.face_patch.iter().filter(|k| **k != u32::MAX).collect::<BTreeSet<_>>().len()
}

#[test]
fn e7a_virtual_topology_merges_faces() {
    let m0 = boxed();
    assert_eq!(n_patches(&m0), 6, "a box has six faces");
    let g = patch_graph(&m0).unwrap();
    let mut sizes: Vec<f64> = g.size.values().copied().collect();
    sizes.sort_by(|a, b| a.partial_cmp(b).unwrap());
    for (k, s) in sizes.iter().enumerate() {
        let want = if k < 2 { 0.01 } else { 0.02 };
        assert!((s - want).abs() < 1e-9, "face area {s} vs {want}");
    }
    // each end face borders the four long faces along an edge of 0.1
    assert!(g.border.values().filter(|l| (**l - 0.1).abs() < 1e-9).count() >= 8);

    // merge by selectors: the top and the bottom face (planes z = +-0.05) become one face
    let mut m = m0.clone();
    let top = vec![Selector::Plane { point: [0.0, 0.0, 0.05], normal: [0.0, 0.0, 1.0], tol: 1e-9 }];
    let bottom = vec![Selector::Plane { point: [0.0, 0.0, -0.05], normal: [0.0, 0.0, 1.0], tol: 1e-9 }];
    let merged = merge_by_selectors(&mut m, &[vec![top[0].clone(), bottom[0].clone()]]);
    assert_eq!(merged, 1);
    assert_eq!(n_patches(&m), 5);
    assert_eq!(m.elems, m0.elems, "the mesh is not changed");
    assert_eq!(m.nodes, m0.nodes);

    // merge small faces: both end faces (0.01 < 0.015) are absorbed
    let mut m = m0.clone();
    let log = merge_small_patches(&mut m, 0.015);
    assert_eq!(log.len(), 2, "{log:?}");
    assert_eq!(n_patches(&m), 4);
    // the largest face stays, nothing below the limit is left
    let g = patch_graph(&m).unwrap();
    assert!(g.size.values().all(|s| *s >= 0.015));
    let total: f64 = g.size.values().sum();
    assert!((total - (2.0 * 0.01 + 4.0 * 0.02)).abs() < 1e-9, "merging does not change the surface area: {total}");

    // the spec form logs the result; a spec that merges nothing logs nothing
    let mut m = m0.clone();
    let line = apply(&mut m, &VtopoSpec { min_size: 0.015, groups: vec![] }).unwrap();
    assert!(line.contains("merged") && line.contains("6 -> 4"), "{line}");
    let mut m = m0.clone();
    assert!(apply(&mut m, &VtopoSpec { min_size: 1e-6, groups: vec![] }).is_none());
    // a mesh without patches is left alone
    let mut bare = m0.clone();
    bare.face_patch.clear();
    assert!(apply(&mut bare, &VtopoSpec { min_size: 1.0, groups: vec![] }).is_none());
}
