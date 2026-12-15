// Isosurface of a volume by marching tetrahedra, written once for the compute (CX) and the mesh-shader (MS) wrapper
// The cell decomposition (6 tetrahedra around the diagonal 0-7), the edge interpolation, the gradient
// normals and the skipping of cells with a corner without data are those of `isosurface` in app/cfd3d.rs, so both give the
// same triangles: sample (i, j, k) is the cell center lo + (i + 1/2, j + 1/2, k + 1/2) h of the volume (volume.rs), a
// cell between 8 samples is skipped when one of them is NaN (a solid) or when all of them are on one side of the level.
// Appended to geom_draw.wgsl.
//
// Bindings (group 0): 1 McParams (uniform), 2 volume (R32Float 3D texture, textureLoad only), 3 bricks (min / max per
// brick of 8 cells, volume.rs). The wrappers add their outputs.

struct McParams {
    n: vec4<u32>,       // samples per axis, number of bricks
    nb: vec4<u32>,      // bricks per axis, capacity in triangles
    origin: vec4<f32>,  // xyz: position of sample (0, 0, 0) in the space of the output
    h: vec4<f32>,       // xyz: sample spacing, w: iso level
}

struct McVert {
    pos: vec4<f32>,     // xyz position, w scalar
    nrm: vec4<f32>,     // xyz gradient, w packed color (0)
}

@group(0) @binding(1) var<uniform> MC: McParams;
@group(0) @binding(2) var vol: texture_3d<f32>;
@group(0) @binding(3) var<storage, read> bricks: array<vec2<f32>>;

// The bit patterns are tested, not the values: fast-math compilers may assume that there is no NaN or infinity.
fn is_nan_f(v: f32) -> bool {
    return (bitcast<u32>(v) & 0x7fffffffu) > 0x7f800000u;
}

fn sample_at(q: vec3<u32>) -> f32 {
    return textureLoad(vol, vec3<i32>(q), 0).x;
}

// A brick without a finite value stores [+inf, -inf]; a brick whose range does not straddle the level has no crossing.
fn brick_skipped(b: vec2<f32>, level: f32) -> bool {
    if (bitcast<u32>(b.x) == 0x7f800000u) {
        return true;
    }
    return b.x >= level || b.y < level;
}

fn brick_coords(brick: u32) -> vec3<u32> {
    let bx = MC.nb.x;
    let by = MC.nb.y;
    return vec3<u32>(brick % bx, (brick / bx) % by, brick / (bx * by));
}

// A marching cell has its 8 samples inside the grid.
fn cell_valid(c: vec3<u32>) -> bool {
    return c.x + 1u < MC.n.x && c.y + 1u < MC.n.y && c.z + 1u < MC.n.z;
}

// Cell `s` (0..511) of a brick.
fn brick_cell(bc: vec3<u32>, s: u32) -> vec3<u32> {
    return bc * 8u + vec3<u32>(s & 7u, (s >> 3u) & 7u, s >> 6u);
}

// Sample of corner `b` (bit 0: x, bit 1: y, bit 2: z) of a cell.
fn corner_q(cell: vec3<u32>, b: u32) -> vec3<u32> {
    return cell + vec3<u32>(b & 1u, (b >> 1u) & 1u, (b >> 2u) & 1u);
}

// Central differences of the samples, one-sided at the border of the grid; a neighbor without data counts as equal to the
// center (the CPU version has no such sample: its solids are filled).
fn mc_gradient(q: vec3<u32>, vc: f32) -> vec3<f32> {
    var g = vec3<f32>(0.0);
    for (var a = 0u; a < 3u; a++) {
        var lo = q;
        var hi = q;
        if (q[a] > 0u) {
            lo[a] = q[a] - 1u;
        }
        hi[a] = min(q[a] + 1u, MC.n[a] - 1u);
        var vl = sample_at(lo);
        var vh = sample_at(hi);
        if (is_nan_f(vl)) {
            vl = vc;
        }
        if (is_nan_f(vh)) {
            vh = vc;
        }
        g[a] = (vh - vl) / (f32(max(hi[a] - lo[a], 1u)) * MC.h[a]);
    }
    return g;
}

// The vertex on the edge between corners `a_in` and `b_in` (values given). The corner with the smaller index goes first,
// so the same edge gives the same bits from every cell and tetrahedron.
fn mc_vertex(cell: vec3<u32>, a_in: u32, b_in: u32, va_in: f32, vb_in: f32, level: f32) -> McVert {
    var a = a_in;
    var b = b_in;
    var va = va_in;
    var vb = vb_in;
    if (a > b) {
        a = b_in;
        b = a_in;
        va = vb_in;
        vb = va_in;
    }
    let qa = corner_q(cell, a);
    let qb = corner_q(cell, b);
    var t = 0.5;
    if (abs(vb - va) > 1e-30) {
        t = clamp((level - va) / (vb - va), 0.0, 1.0);
    }
    let pa = MC.origin.xyz + vec3<f32>(qa) * MC.h.xyz;
    let pb = MC.origin.xyz + vec3<f32>(qb) * MC.h.xyz;
    let ga = mc_gradient(qa, va);
    let gb = mc_gradient(qb, vb);
    var o: McVert;
    o.pos = vec4<f32>(pa + t * (pb - pa), level);
    o.nrm = vec4<f32>(ga + t * (gb - ga), 0.0);
    return o;
}

// Loads the 8 samples of a cell; false when one has no data (NaN) or all are on one side of the level.
fn mc_load_cell(cell: vec3<u32>, vals: ptr<function, array<f32, 8>>, level: f32) -> bool {
    var any_in = false;
    var any_out = false;
    for (var b = 0u; b < 8u; b++) {
        let v = sample_at(corner_q(cell, b));
        if (is_nan_f(v)) {
            return false;
        }
        (*vals)[b] = v;
        if (v >= level) {
            any_in = true;
        } else {
            any_out = true;
        }
    }
    return any_in && any_out;
}

// Triangles of tetrahedron `t` (0..5) of a cell whose corner values are in `vals`: 0, 1 or 2, written as 3 or 6 vertices to
// `out` from index `base` on. Corners are inside when the value is >= the level.
fn mc_tet(cell: vec3<u32>, t: u32, vals: ptr<function, array<f32, 8>>, level: f32, out: ptr<function, array<McVert, 36>>, base: u32) -> u32 {
    var tets = array<vec4<u32>, 6>(
        vec4<u32>(0u, 1u, 3u, 7u), vec4<u32>(0u, 3u, 2u, 7u), vec4<u32>(0u, 2u, 6u, 7u),
        vec4<u32>(0u, 6u, 4u, 7u), vec4<u32>(0u, 4u, 5u, 7u), vec4<u32>(0u, 5u, 1u, 7u));
    let tc = tets[t];
    var ins = array<u32, 4>(0u, 0u, 0u, 0u);
    var outs = array<u32, 4>(0u, 0u, 0u, 0u);
    var ni = 0u;
    var no = 0u;
    for (var k = 0u; k < 4u; k++) {
        let c = tc[k];
        if ((*vals)[c] >= level) {
            ins[ni] = c;
            ni++;
        } else {
            outs[no] = c;
            no++;
        }
    }
    if (ni == 1u || ni == 3u) {
        // one corner on one side: the triangle cuts its three edges
        var lone = ins[0];
        var r = vec3<u32>(outs[0], outs[1], outs[2]);
        if (ni == 3u) {
            lone = outs[0];
            r = vec3<u32>(ins[0], ins[1], ins[2]);
        }
        let vl = (*vals)[lone];
        (*out)[base] = mc_vertex(cell, lone, r.x, vl, (*vals)[r.x], level);
        (*out)[base + 1u] = mc_vertex(cell, lone, r.y, vl, (*vals)[r.y], level);
        (*out)[base + 2u] = mc_vertex(cell, lone, r.z, vl, (*vals)[r.z], level);
        return 1u;
    }
    if (ni == 2u) {
        // two and two: the quadrilateral of the four cut edges, as two triangles
        let i0 = ins[0];
        let i1 = ins[1];
        let o0 = outs[0];
        let o1 = outs[1];
        let a = mc_vertex(cell, i0, o0, (*vals)[i0], (*vals)[o0], level);
        let b = mc_vertex(cell, i0, o1, (*vals)[i0], (*vals)[o1], level);
        let e = mc_vertex(cell, i1, o1, (*vals)[i1], (*vals)[o1], level);
        let f = mc_vertex(cell, i1, o0, (*vals)[i1], (*vals)[o0], level);
        (*out)[base] = a;
        (*out)[base + 1u] = b;
        (*out)[base + 2u] = e;
        (*out)[base + 3u] = a;
        (*out)[base + 4u] = e;
        (*out)[base + 5u] = f;
        return 2u;
    }
    return 0u;
}

// All triangles of a cell (at most 12): the vertex count is 3 times the returned number.
fn mc_cell(cell: vec3<u32>, level: f32, out: ptr<function, array<McVert, 36>>) -> u32 {
    var vals: array<f32, 8>;
    if (!mc_load_cell(cell, &vals, level)) {
        return 0u;
    }
    var n = 0u;
    for (var t = 0u; t < 6u; t++) {
        n += mc_tet(cell, t, &vals, level, out, n * 3u);
    }
    return n;
}
