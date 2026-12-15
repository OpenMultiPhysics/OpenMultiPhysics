// CX wrapper of the isosurface stage: one workgroup per brick skips the bricks whose [min, max] excludes the level, the
// threads march the 512 cells of the others and append triangles to `tri_out` (3 vertices each, drawn by `vs_cx` of
// geom_cx.wgsl). Appended to geom_draw.wgsl and mc_common.wgsl.
//
// Extra bindings: 8 output vertices, 9 counters (the arguments of draw_indirect and two statistics):
// [vertex_count, instance_count (set by the host), first_vertex, first_instance, triangles wanted, vertices written].

@group(0) @binding(8) var<storage, read_write> tri_out: array<McVert>;
@group(0) @binding(9) var<storage, read_write> tri_args: array<atomic<u32>>;

@compute @workgroup_size(64, 1, 1)
fn mc_cx_main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let brick = wid.x + wid.y * 65535u;
    if (brick >= MC.n.w) {
        return;
    }
    let level = MC.h.w;
    if (brick_skipped(bricks[brick], level)) {
        return;
    }
    let bc = brick_coords(brick);
    let cap = MC.nb.w * 3u;
    for (var s = li; s < 512u; s += 64u) {
        let cell = brick_cell(bc, s);
        if (!cell_valid(cell)) {
            continue;
        }
        var tv: array<McVert, 36>;
        let nt = mc_cell(cell, level, &tv);
        if (nt == 0u) {
            continue;
        }
        let base = atomicAdd(&tri_args[0], nt * 3u);
        atomicAdd(&tri_args[4], nt);
        let end = base + nt * 3u;
        if (end <= cap) {
            for (var i = 0u; i < nt * 3u; i++) {
                tri_out[base + i] = tv[i];
            }
            atomicMax(&tri_args[5], end);
        }
    }
}

// The vertex count of the draw is what was written without a gap (the capacity may have been exceeded).
@compute @workgroup_size(1, 1, 1)
fn mc_cx_finalize() {
    atomicStore(&tri_args[0], atomicLoad(&tri_args[5]));
}
