//! Watertightness on the GPU: rays through the shared vertices and edges of a closed mesh must not leak. The mesh
//! is the octasphere (512 triangles at level 3 in the quick check), axis-aligned and rotated; the rays go from the center to
//! the vertices, from random interior points to the vertices, to edge midpoints and to random points on the edges. All
//! of them cross the closed surface, so every one must report a hit: the number of leaks is exactly 0 for each kind of ray
//! (no tolerance: the sign test of the watertight algorithm is exact on shared edges). The CPU twin of this test is
//! `octasphere_watertight_no_leaks`. Skips without a graphics adapter.

use crate::util::*;

#[test]
fn gpu_rays_through_shared_edges_do_not_leak() {
    let Some(c) = gpu_check("crack") else { return };
    let meshes = arr(&c["meshes"]);
    assert_eq!(meshes.len(), 2, "axis aligned and rotated");
    for m in meshes {
        let name = m["mesh"].as_str().unwrap_or("?");
        assert!(num(&m["rays"]) >= 6000.0, "{name}: only {} rays", m["rays"]);
        assert!(num(&m["triangles"]) >= 512.0, "{name}: only {} triangles", m["triangles"]);
        for (kind, leaks) in m["leaks"].as_object().expect("leaks by kind") {
            assert_eq!(num(leaks), 0.0, "{name}: {leaks} rays of kind {kind} leaked");
        }
    }
    assert!(c["pass"].as_bool().unwrap_or(false), "the crack check reports a failure: {c}");
}
