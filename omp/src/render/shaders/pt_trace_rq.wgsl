// Tier T2 ray queries of the integrator: closest hit and shadow ray through hardware ray queries This file replaces pt_trace_bvh.wgsl; the shading code is the same for both tiers. The host prepends the line
// `enable wgpu_ray_query;` (an enable directive must precede every declaration of the module).
//
// Acceleration structure (render/pt_rq.rs): the triangles of the T1 BVH in leaf order are one BLAS (instance mask 1), so the primitive
// index of a hit is the slot the shading code expects. Spheres, then capsules, are one BLAS of axis-aligned boxes (instance mask 2):
// a box candidate is intersected here with the exact tests of pt_geom.wgsl and committed with rayQueryGenerateIntersection. The primitive
// index p of a box is a sphere slot for p < roots2.y (the sphere count) and the capsule slot p - roots2.y otherwise. With
// RQ_PROCEDURAL false the host builds no box BLAS and the spheres and capsules are traversed with the T1 BVH (a fallback for drivers
// that mishandle procedural geometry); the closest hit of the two parts is kept in one Hit.
//
// Binding 10: the top level acceleration structure.

@group(0) @binding(10) var tlas: acceleration_structure;

const RQ_PROCEDURAL: bool = /*PROCEDURAL*/true;
const RQ_MASK_TRI: u32 = 1u;
const RQ_MASK_BOX: u32 = 2u;

// Closest hit of the ray o + t d (d unit length) over all primitives.
fn intersect(o: vec3<f32>, d: vec3<f32>) -> Hit {
    var hit = new_hit(BIG);
    if (F.roots.x != NONE) {
        var rq: ray_query;
        let rq_desc = RayDesc(0u, RQ_MASK_TRI, 0.0, BIG, o, d);
        rayQueryInitialize(&rq, tlas, rq_desc);
        loop {
            if (!rayQueryProceed(&rq)) {
                break;
            }
            // the triangle geometry is opaque and commits by itself; a candidate would only appear on a driver that ignores that
            let c = rayQueryGetCandidateIntersection(&rq);
            if (c.kind == RAY_QUERY_INTERSECTION_TRIANGLE) {
                rayQueryConfirmIntersection(&rq);
            }
        }
        let ci = rayQueryGetCommittedIntersection(&rq);
        if (ci.kind == RAY_QUERY_INTERSECTION_TRIANGLE) {
            hit.t = ci.t;
            hit.kind = KIND_TRI;
            hit.prim = ci.primitive_index;
            // hardware barycentrics (u, v) weigh the second and third vertex
            hit.b = vec3<f32>(1.0 - ci.barycentrics.x - ci.barycentrics.y, ci.barycentrics.x, ci.barycentrics.y);
        }
    }
    if (RQ_PROCEDURAL) {
        if (F.roots.y != NONE || F.roots.z != NONE) {
            // the boxes are limited to the closest triangle; every committed box hit lowers the limit of the query, so hit.t is both
            let n_sph = F.roots2.y;
            var rb: ray_query;
            let rb_desc = RayDesc(0u, RQ_MASK_BOX, 0.0, hit.t, o, d);
            rayQueryInitialize(&rb, tlas, rb_desc);
            loop {
                if (!rayQueryProceed(&rb)) {
                    break;
                }
                let c = rayQueryGetCandidateIntersection(&rb);
                if (c.kind == RAY_QUERY_INTERSECTION_AABB) {
                    let p = c.primitive_index;
                    var t = -1.0;
                    var kind = KIND_SPHERE;
                    var slot = p;
                    if (p < n_sph) {
                        let cr = prims[F.roots.w + 3u * p];
                        t = hit_sphere(o, d, cr.xyz, cr.w, 0.0, hit.t);
                    } else {
                        kind = KIND_CAPSULE;
                        slot = p - n_sph;
                        let pa = prims[F.roots2.x + 3u * slot];
                        let pb = prims[F.roots2.x + 3u * slot + 1u];
                        t = hit_capsule(o, d, pa.xyz, pb.xyz, pa.w, 0.0, hit.t);
                    }
                    if (t > 0.0) {
                        hit.t = t;
                        hit.kind = kind;
                        hit.prim = slot;
                        let gen_t1 = t;
                        rayQueryGenerateIntersection(&rb, gen_t1);
                    }
                }
            }
        }
    } else {
        let inv_d = safe_inv_dir(d);
        let wr = wray_make(o, d);
        if (F.roots.y != NONE) {
            trace_kind(KIND_SPHERE, F.roots.y, o, d, inv_d, wr, &hit);
        }
        if (F.roots.z != NONE) {
            trace_kind(KIND_CAPSULE, F.roots.z, o, d, inv_d, wr, &hit);
        }
    }
    return hit;
}

// Multiplicative RGB shadow transmittance along (0, t_max). When the scene has translucent or transmissive
// surfaces (FLAG_TRANSPARENT, or FLAG_TRANSMISSIVE with allow_glass) the triangles are reported as candidates
// (forced non-opaque) and each hit attenuates `tr` deterministically (matching `shadow_trans_bvh`).
fn shadow_trans(o: vec3<f32>, d: vec3<f32>, t_max: f32, allow_glass: bool) -> vec3<f32> {
    let check_meta = ((F.cfg.y & FLAG_TRANSPARENT) != 0u) || (allow_glass && ((F.cfg.y & FLAG_TRANSMISSIVE) != 0u));
    var tr = vec3<f32>(1.0);
    var abs_tau = vec3<f32>(0.0);
    if (F.roots.x != NONE) {
        var rq: ray_query;
        var flags = RAY_FLAG_TERMINATE_ON_FIRST_HIT;
        if (check_meta) {
            flags = RAY_FLAG_FORCE_NO_OPAQUE;
        }
        let rq_desc = RayDesc(flags, RQ_MASK_TRI, 0.0, t_max, o, d);
        rayQueryInitialize(&rq, tlas, rq_desc);
        loop {
            if (!rayQueryProceed(&rq)) {
                break;
            }
            let c = rayQueryGetCandidateIntersection(&rq);
            if (c.kind == RAY_QUERY_INTERSECTION_TRIANGLE) {
                if (!check_meta) {
                    rayQueryTerminate(&rq);
                    return vec3<f32>(0.0);
                }
                let t_rec = tris[c.primitive_index];
                let bary = vec3<f32>(1.0 - c.barycentrics.x - c.barycentrics.y, c.barycentrics.x, c.barycentrics.y);
                if (tri_shadow_hit(t_rec.i0, t_rec.v0, t_rec.v1, t_rec.v2, bary, d, c.t, allow_glass, &tr, &abs_tau)) {
                    rayQueryTerminate(&rq);
                    return vec3<f32>(0.0);
                }
            }
        }
        if (!check_meta && rayQueryGetCommittedIntersection(&rq).kind != RAY_QUERY_INTERSECTION_NONE) {
            return vec3<f32>(0.0);
        }
    }
    if (RQ_PROCEDURAL) {
        if (F.roots.y != NONE || F.roots.z != NONE) {
            let n_sph = F.roots2.y;
            var rb: ray_query;
            let rb_desc = RayDesc(0u, RQ_MASK_BOX, 0.0, t_max, o, d);
            rayQueryInitialize(&rb, tlas, rb_desc);
            loop {
                if (!rayQueryProceed(&rb)) {
                    break;
                }
                let c = rayQueryGetCandidateIntersection(&rb);
                if (c.kind == RAY_QUERY_INTERSECTION_AABB) {
                    let p = c.primitive_index;
                    var blocked = false;
                    if (p < n_sph) {
                        let b = F.roots.w + 3u * p;
                        let cr = prims[b];
                        let t = hit_sphere(o, d, cr.xyz, cr.w, 0.0, t_max);
                        if (t > 0.0) {
                            blocked = !check_meta || sphere_shadow_hit(p, F.roots.w, o, d, t, allow_glass, &tr, &abs_tau);
                        }
                    } else {
                        let slot = p - n_sph;
                        let b = F.roots2.x + 3u * slot;
                        let pa = prims[b];
                        let pb = prims[b + 1u];
                        let t = hit_capsule(o, d, pa.xyz, pb.xyz, pa.w, 0.0, t_max);
                        if (t > 0.0) {
                            blocked = !check_meta || capsule_shadow_hit(slot, F.roots2.x, o, d, t, pa, pb, allow_glass, &tr, &abs_tau);
                        }
                    }
                    if (blocked) {
                        rayQueryTerminate(&rb);
                        return vec3<f32>(0.0);
                    }
                }
            }
        }
    } else {
        let inv_d = safe_inv_dir(d);
        let wr = wray_make(o, d);
        if (F.roots.y != NONE && occluded_kind_tr(KIND_SPHERE, F.roots.y, o, d, inv_d, wr, t_max, allow_glass, &tr, &abs_tau)) {
            return vec3<f32>(0.0);
        }
        if (F.roots.z != NONE && occluded_kind_tr(KIND_CAPSULE, F.roots.z, o, d, inv_d, wr, t_max, allow_glass, &tr, &abs_tau)) {
            return vec3<f32>(0.0);
        }
    }
    return tr * exp(-max(abs_tau, vec3<f32>(0.0)));
}

// Whether anything blocks the segment (0, t_max).
fn occluded(o: vec3<f32>, d: vec3<f32>, t_max: f32) -> bool {
    return max3(shadow_trans(o, d, t_max, false)) < 0.5;
}
