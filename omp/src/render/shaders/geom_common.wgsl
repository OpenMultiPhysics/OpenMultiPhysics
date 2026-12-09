// Shared by the mesh-shader (MS) and the compute (CX) geometry paths: the data layout, the meshlet
// culling test and the per-frame deformation, written once. Only the entry points differ. Appended to geom_draw.wgsl.
//
// Bindings (group 0): 0 params G and 10 colormap (geom_draw.wgsl), 1 rest positions (xyz, scalar), 2 normals (w: packed
// color), 3 per-frame displacements (xyz, node value), 4 meshlets, 5 meshlet vertex indices, 6 meshlet triangles (three
// 8-bit local indices per u32).
//
// Per frame only binding 3 (and the uniform) changes: the topology, the rest positions and the meshlets stay.

struct Meshlet {
    vertex_offset: u32,
    vertex_count: u32,
    triangle_offset: u32,
    triangle_count: u32,
    center: vec3<f32>,
    radius: f32,
    cone_axis: vec3<f32>,
    cone_cutoff: f32,
}

@group(0) @binding(1) var<storage, read> rest: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> nrm: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> disp: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> meshlets: array<Meshlet>;
@group(0) @binding(5) var<storage, read> mverts: array<u32>;
@group(0) @binding(6) var<storage, read> mtris: array<u32>;

// Conservative meshlet test: frustum planes against the bounding sphere (grown by the largest displacement), and the
// normal cone against the viewer position. The cone uses the rest normals, so it is only valid for closed, undeformed
// surfaces: the host sets the flag only then.
fn meshlet_visible(m: Meshlet) -> bool {
    let r = m.radius + G.range.w * abs(G.range.z);
    if ((G.counts.z & 1u) != 0u) {
        for (var i = 0u; i < 6u; i++) {
            if (dot(G.planes[i].xyz, m.center) + G.planes[i].w < -r) {
                return false;
            }
        }
    }
    if ((G.counts.z & 2u) != 0u) {
        let v = m.center - G.cam.xyz;
        if (dot(v, m.cone_axis) >= m.cone_cutoff * length(v) + r) {
            return false;
        }
    }
    return true;
}

fn deformed(v: u32) -> vec3<f32> {
    return rest[v].xyz + disp[v].xyz * G.range.z;
}

// The field value of a vertex: the node value of the frame (disp.w) when the flag says so, else the static one.
fn vertex_scalar(v: u32) -> f32 {
    return select(rest[v].w, disp[v].w, (G.counts.z & 4u) != 0u);
}

fn unpack_tri(p: u32) -> vec3<u32> {
    return vec3<u32>(p & 255u, (p >> 8u) & 255u, (p >> 16u) & 255u);
}
