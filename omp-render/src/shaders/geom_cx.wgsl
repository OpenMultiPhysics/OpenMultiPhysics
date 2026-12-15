// CX path: a compute pass deforms the vertices into a vertex buffer, a second one culls meshlets and writes the indices of
// the visible triangles and the indirect draw arguments; the render pass draws with draw_indexed_indirect.
// Appended to geom_draw.wgsl and geom_common.wgsl. Extra bindings: 7 output vertices, 8 output indices, 11 index offsets of the meshlets, 9 arguments
// ([index_count, instance_count, first_index, base_vertex, first_instance, visible meshlets]).
//
// `vs_cx` also draws the triangle buffers of the other CX stages (isosurface, tubes, glyphs, particles): they write
// the same 32-byte vertex (position + scalar, normal + packed color).

struct OutVertex {
    pos: vec4<f32>,  // xyz position, w scalar
    nrm: vec4<f32>,  // xyz normal, w packed color
}

@group(0) @binding(7) var<storage, read_write> out_verts: array<OutVertex>;
@group(0) @binding(8) var<storage, read_write> out_idx: array<u32>;
@group(0) @binding(9) var<storage, read_write> args: array<atomic<u32>>;
@group(0) @binding(11) var<storage, read_write> offs: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn cx_deform(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= G.counts.y) {
        return;
    }
    out_verts[i] = OutVertex(vec4<f32>(deformed(i), vertex_scalar(i)), nrm[i]);
}

// The visible meshlets are compacted in meshlet order (an exclusive prefix sum of their index counts), so the index buffer,
// and with it the order in which equal-depth fragments are resolved, is the same in every frame and run.
var<workgroup> scan: array<u32, 256>;

@compute @workgroup_size(256, 1, 1)
fn cx_scan(@builtin(local_invocation_index) li: u32) {
    let n = G.counts.x;
    let per = (n + 255u) / 256u;
    let lo = min(li * per, n);
    let hi = min(lo + per, n);
    var sum = 0u;
    var vis = 0u;
    for (var i = lo; i < hi; i++) {
        let m = meshlets[i];
        if (meshlet_visible(m)) {
            sum += m.triangle_count * 3u;
            vis += 1u;
        }
    }
    scan[li] = sum;
    workgroupBarrier();
    for (var d = 1u; d < 256u; d = d << 1u) {
        var add = 0u;
        if (li >= d) {
            add = scan[li - d];
        }
        workgroupBarrier();
        scan[li] += add;
        workgroupBarrier();
    }
    var run = scan[li] - sum;
    for (var i = lo; i < hi; i++) {
        let m = meshlets[i];
        if (meshlet_visible(m)) {
            offs[i] = run;
            run += m.triangle_count * 3u;
        }
    }
    if (li == 255u) {
        atomicStore(&args[0], scan[255]);
    }
    atomicAdd(&args[5], vis);
}

@compute @workgroup_size(64, 1, 1)
fn cx_cull(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let mi = wid.x;
    let m = meshlets[mi];
    if (!meshlet_visible(m)) {
        return;
    }
    let base = offs[mi];
    for (var t = li; t < m.triangle_count; t += 64u) {
        let l = unpack_tri(mtris[m.triangle_offset + t]);
        let o = base + 3u * t;
        out_idx[o] = mverts[m.vertex_offset + l.x];
        out_idx[o + 1u] = mverts[m.vertex_offset + l.y];
        out_idx[o + 2u] = mverts[m.vertex_offset + l.z];
    }
}

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) nrm: vec3<f32>,
    @location(1) t: f32,
    @location(2) col: vec4<f32>,
}

@vertex
fn vs_cx(@location(0) p: vec4<f32>, @location(1) n: vec4<f32>) -> VsOut {
    var o: VsOut;
    o.pos = G.mvp * vec4<f32>(p.xyz, 1.0);
    o.nrm = n.xyz;
    o.t = (p.w - G.range.x) * G.range.y;
    o.col = unpack_vcolor(n.w);
    return o;
}
