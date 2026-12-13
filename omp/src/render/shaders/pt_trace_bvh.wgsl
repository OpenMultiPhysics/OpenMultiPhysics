// Tier T1 ray queries of the integrator: closest hit and shadow ray by the compute-shader BVH traversal of pt_geom.wgsl.
// The integrator (pt_main.wgsl) calls `intersect`, `occluded`, and `shadow_trans`; pt_trace_rq.wgsl defines the same three functions with
// hardware ray queries (tier T2), so the shading code is shared by both tiers.

// Closest hit of the ray o + t d (d unit length) over all primitives.
fn intersect(o: vec3<f32>, d: vec3<f32>) -> Hit {
    return intersect_bvh(o, d);
}

// Multiplicative RGB shadow transmittance along (0, t_max).
fn shadow_trans(o: vec3<f32>, d: vec3<f32>, t_max: f32, allow_glass: bool) -> vec3<f32> {
    return shadow_trans_bvh(o, d, t_max, allow_glass);
}

// Whether anything blocks the segment (0, t_max).
fn occluded(o: vec3<f32>, d: vec3<f32>, t_max: f32) -> bool {
    return occluded_bvh(o, d, t_max);
}
