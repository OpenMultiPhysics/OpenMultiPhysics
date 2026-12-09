// MS wrapper of the expansion stages: one mesh workgroup per group of items (up to 20 triangles), no task stage; thread `i`
// makes triangle `i` of the group. Placed after `enable wgpu_mesh_shader;`, geom_draw.wgsl and geom_expand.wgsl, and
// before geom_frag.wgsl.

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
    @builtin(vertices) vertices: array<VertexOut, 60>,
    @builtin(primitives) primitives: array<PrimitiveOut, 20>,
    @builtin(vertex_count) vertex_count: u32,
    @builtin(primitive_count) primitive_count: u32,
}

var<workgroup> mo: MeshOutput;

@mesh(mo) @workgroup_size(32, 1, 1)
fn ex_ms(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let tpi = tris_per_item(EX.kind.x);
    let ipg = items_per_group(EX.kind.x);
    let n = ipg * tpi;
    mo.vertex_count = 3u * n;
    mo.primitive_count = n;
    if (li < n) {
        let group = wid.x + wid.y * 65535u;
        var tv: array<ExVert, 3>;
        expand_tri(group * ipg + li / tpi, li % tpi, &tv);
        for (var j = 0u; j < 3u; j++) {
            let o = 3u * li + j;
            mo.vertices[o].pos = G.mvp * vec4<f32>(tv[j].pos.xyz, 1.0);
            mo.vertices[o].nrm = tv[j].nrm.xyz;
            mo.vertices[o].t = (tv[j].pos.w - G.range.x) * G.range.y;
            mo.vertices[o].col = unpack_vcolor(tv[j].nrm.w);
        }
        mo.primitives[li].indices = vec3<u32>(3u * li, 3u * li + 1u, 3u * li + 2u);
    }
}
