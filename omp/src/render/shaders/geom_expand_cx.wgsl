// CX wrapper of the expansion stages: one thread per triangle writes its three vertices to the slot `3 * (item * tris + k)`
// of `tri_out` (drawn by `vs_cx` of geom_cx.wgsl with a vertex count known on the host). Appended to geom_draw.wgsl and
// geom_expand.wgsl. Extra binding: 8 output vertices.

@group(0) @binding(8) var<storage, read_write> tri_out: array<ExVert>;

@compute @workgroup_size(64, 1, 1)
fn ex_cx_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tpi = tris_per_item(EX.kind.x);
    let total = EX.kind.y * tpi;
    // the host spreads more than 65535 workgroups over y
    let g = gid.x + gid.y * 4194240u;
    if (g >= total) {
        return;
    }
    var tv: array<ExVert, 3>;
    expand_tri(g / tpi, g % tpi, &tv);
    tri_out[3u * g] = tv[0];
    tri_out[3u * g + 1u] = tv[1];
    tri_out[3u * g + 2u] = tv[2];
}
