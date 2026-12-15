// MS wrapper of the isosurface stage. A task workgroup per brick skips the bricks whose [min, max] excludes the level and
// lists the cells with a crossing in the payload; one mesh workgroup per listed cell emits its triangles, 6 threads for
// the 6 tetrahedra with a fixed slot of 2 triangles each (unused slots are degenerate and produce no pixels).
// Placed after `enable wgpu_mesh_shader;`, geom_draw.wgsl and mc_common.wgsl. Extra binding: 9 statistics
// [crossing cells, unused, unused, unused].

struct McPayload {
    cells: array<u32, 512>,
    brick: u32,
}

var<task_payload> payload: McPayload;
var<workgroup> n_cross: atomic<u32>;
var<workgroup> wg_skip: u32;

@group(0) @binding(9) var<storage, read_write> stats: array<atomic<u32>>;

@task @payload(payload) @workgroup_size(64, 1, 1)
fn mc_ts(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) -> @builtin(mesh_task_size) vec3<u32> {
    let brick = wid.x + wid.y * 65535u;
    let level = MC.h.w;
    if (li == 0u) {
        atomicStore(&n_cross, 0u);
        wg_skip = 1u;
        if (brick < MC.n.w && !brick_skipped(bricks[brick], level)) {
            wg_skip = 0u;
        }
        payload.brick = brick;
    }
    workgroupBarrier();
    if (wg_skip == 0u) {
        let bc = brick_coords(brick);
        for (var s = li; s < 512u; s += 64u) {
            let cell = brick_cell(bc, s);
            if (cell_valid(cell)) {
                var vals: array<f32, 8>;
                if (mc_load_cell(cell, &vals, level)) {
                    let k = atomicAdd(&n_cross, 1u);
                    payload.cells[k] = s;
                }
            }
        }
    }
    workgroupBarrier();
    let n = atomicLoad(&n_cross);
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
    @builtin(vertices) vertices: array<VertexOut, 36>,
    @builtin(primitives) primitives: array<PrimitiveOut, 12>,
    @builtin(vertex_count) vertex_count: u32,
    @builtin(primitive_count) primitive_count: u32,
}

var<workgroup> mo: MeshOutput;

@mesh(mo) @payload(payload) @workgroup_size(8, 1, 1)
fn mc_ms(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    mo.vertex_count = 36u;
    mo.primitive_count = 12u;
    if (li < 6u) {
        let level = MC.h.w;
        let cell = brick_cell(brick_coords(payload.brick), payload.cells[wid.x]);
        var vals: array<f32, 8>;
        var tv: array<McVert, 36>;
        var nt = 0u;
        if (mc_load_cell(cell, &vals, level)) {
            nt = mc_tet(cell, li, &vals, level, &tv, 0u);
        }
        for (var j = 0u; j < 6u; j++) {
            let o = li * 6u + j;
            if (j < nt * 3u) {
                mo.vertices[o].pos = G.mvp * vec4<f32>(tv[j].pos.xyz, 1.0);
                mo.vertices[o].nrm = tv[j].nrm.xyz;
                mo.vertices[o].t = (tv[j].pos.w - G.range.x) * G.range.y;
            } else {
                mo.vertices[o].pos = vec4<f32>(0.0, 0.0, 0.0, 1.0);
                mo.vertices[o].nrm = vec3<f32>(0.0);
                mo.vertices[o].t = 0.0;
            }
            mo.vertices[o].col = vec4<f32>(0.0);
        }
        mo.primitives[li * 2u].indices = vec3<u32>(li * 6u, li * 6u + 1u, li * 6u + 2u);
        mo.primitives[li * 2u + 1u].indices = vec3<u32>(li * 6u + 3u, li * 6u + 4u, li * 6u + 5u);
    }
}
