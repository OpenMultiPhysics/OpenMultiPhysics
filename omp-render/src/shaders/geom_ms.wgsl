// MS path: a task shader culls 32 meshlets per workgroup and passes the visible ids as payload; a mesh shader per
// visible meshlet deforms its vertices and emits its triangles. Placed after `enable wgpu_mesh_shader;`, geom_draw.wgsl
// and geom_common.wgsl. Extra binding: 9 statistics (visible meshlets).

const TASK_GROUP: u32 = 32u;

struct TaskPayload {
    ids: array<u32, 32>,
}

var<task_payload> payload: TaskPayload;
var<workgroup> vis_flags: array<u32, 32>;

@group(0) @binding(9) var<storage, read_write> stats: array<atomic<u32>>;

// The ids of the visible meshlets go into the payload in meshlet order (a rank from the flags, not an atomic counter), so the
// order of the emitted triangles is the same in every frame and run.
@task @payload(payload) @workgroup_size(32, 1, 1)
fn ts_main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) -> @builtin(mesh_task_size) vec3<u32> {
    let mi = wid.x * TASK_GROUP + li;
    var visible = 0u;
    if (mi < G.counts.x && meshlet_visible(meshlets[mi])) {
        visible = 1u;
    }
    vis_flags[li] = visible;
    workgroupBarrier();
    var rank = 0u;
    var n = 0u;
    for (var j = 0u; j < TASK_GROUP; j++) {
        if (j < li) {
            rank += vis_flags[j];
        }
        n += vis_flags[j];
    }
    if (visible != 0u) {
        payload.ids[rank] = mi;
    }
    if (li == 0u) {
        atomicAdd(&stats[0], n);
    }
    return vec3<u32>(n, 1u, 1u);
}

struct VertexOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) nrm: vec3<f32>,
    @location(1) t: f32,
    @location(2) col: vec4<f32>,
}

struct PrimitiveOut {
    @builtin(triangle_indices) indices: vec3<u32>,
}

struct MeshOutput {
    @builtin(vertices) vertices: array<VertexOut, 64>,
    @builtin(primitives) primitives: array<PrimitiveOut, 124>,
    @builtin(vertex_count) vertex_count: u32,
    @builtin(primitive_count) primitive_count: u32,
}

var<workgroup> mo: MeshOutput;

@mesh(mo) @payload(payload) @workgroup_size(64, 1, 1)
fn ms_main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let mi = payload.ids[wid.x];
    let m = meshlets[mi];
    mo.vertex_count = m.vertex_count;
    mo.primitive_count = m.triangle_count;
    if (li < m.vertex_count) {
        let v = mverts[m.vertex_offset + li];
        mo.vertices[li].pos = G.mvp * vec4<f32>(deformed(v), 1.0);
        mo.vertices[li].nrm = nrm[v].xyz;
        mo.vertices[li].t = (vertex_scalar(v) - G.range.x) * G.range.y;
        mo.vertices[li].col = unpack_vcolor(nrm[v].w);
    }
    for (var t = li; t < m.triangle_count; t += 64u) {
        mo.primitives[t].indices = unpack_tri(mtris[m.triangle_offset + t]);
    }
}
