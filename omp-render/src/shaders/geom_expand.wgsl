// Expansion of polylines and points into triangles on the GPU, written once for the compute (CX) and the mesh-shader (MS)
// wrapper: smooth streamline tubes, cone glyphs for vector fields and camera-facing particle quads.
// Every item makes a fixed number of triangles (an invalid or zero item makes degenerate ones), so triangle `k` of item `i`
// has the fixed slot `i * tris_per_item + k` and no counter is needed. Appended to geom_draw.wgsl.
//
// Bindings (group 0): 1 ExParams (uniform), 2 points (xyz position, w field value), 3 vectors (glyph direction times
// magnitude; unused by the other kinds).
//
// kind 0, tube: item i is the segment from points[i] to points[i + 1] (a point with a NaN coordinate breaks the polyline).
// kind 1, glyph: a cone at points[i] along vectors[i], of length |vector| * size.y and base radius size.x (0: a quarter of
// the length). kind 2, particle: a quad of half width size.x facing the camera (right, up) with sphere-like normals.

const SIDES: u32 = 8u;
const TAU: f32 = 6.283185307179586;

struct ExParams {
    kind: vec4<u32>,    // x: kind, y: items, z: packed color (0: use the field colormap), w: unused
    size: vec4<f32>,    // x: radius, y: glyph length per unit vector, z, w: unused
    right: vec4<f32>,   // camera right (particle quads)
    up: vec4<f32>,      // camera up
}

struct ExVert {
    pos: vec4<f32>,     // xyz position, w field value
    nrm: vec4<f32>,     // xyz normal, w packed color
}

@group(0) @binding(1) var<uniform> EX: ExParams;
@group(0) @binding(2) var<storage, read> points: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> vectors: array<vec4<f32>>;

fn tris_per_item(kind: u32) -> u32 {
    return select(2u * SIDES, 2u, kind == 2u);
}

// Items of one mesh workgroup (at most 20 triangles, 60 vertices).
fn items_per_group(kind: u32) -> u32 {
    return max(20u / tris_per_item(kind), 1u);
}

fn finite_f(v: f32) -> bool {
    return (bitcast<u32>(v) & 0x7f800000u) != 0x7f800000u;
}

fn finite_v(p: vec4<f32>) -> bool {
    return finite_f(p.x) && finite_f(p.y) && finite_f(p.z);
}

fn ex_color() -> f32 {
    return bitcast<f32>(EX.kind.z);
}

fn ex_value(w: f32) -> f32 {
    return select(0.0, w, finite_f(w));
}

fn ex_vert(p: vec3<f32>, n: vec3<f32>, w: f32) -> ExVert {
    return ExVert(vec4<f32>(p, ex_value(w)), vec4<f32>(n, ex_color()));
}

fn ex_degenerate(out: ptr<function, array<ExVert, 3>>, p: vec3<f32>) {
    let v = ExVert(vec4<f32>(p, 0.0), vec4<f32>(0.0));
    (*out)[0] = v;
    (*out)[1] = v;
    (*out)[2] = v;
}

// A unit vector perpendicular to `e`, and a second one completing the frame (the frame of `tube` in scene.rs).
fn frame_of(e: vec3<f32>) -> mat2x3<f32> {
    var h = vec3<f32>(1.0, 0.0, 0.0);
    if (abs(e.z) < 0.9) {
        h = vec3<f32>(0.0, 0.0, 1.0);
    }
    let u = normalize(cross(e, h));
    return mat2x3<f32>(u, cross(e, u));
}

fn ring(f: mat2x3<f32>, i: u32) -> vec3<f32> {
    let th = TAU * f32(i % SIDES) / f32(SIDES);
    return f[0] * cos(th) + f[1] * sin(th);
}

fn tube_tri(item: u32, k: u32, out: ptr<function, array<ExVert, 3>>) {
    let pa = points[item];
    let pb = points[item + 1u];
    let d = pb.xyz - pa.xyz;
    let l = length(d);
    if (!finite_v(pa) || !finite_v(pb) || !(l > 1e-12)) {
        ex_degenerate(out, select(vec3<f32>(0.0), pa.xyz, finite_v(pa)));
        return;
    }
    let f = frame_of(d / l);
    let side = k / 2u;
    let n0 = ring(f, side);
    let n1 = ring(f, side + 1u);
    let r = EX.size.x;
    if ((k & 1u) == 0u) {
        (*out)[0] = ex_vert(pa.xyz + n0 * r, n0, pa.w);
        (*out)[1] = ex_vert(pa.xyz + n1 * r, n1, pa.w);
        (*out)[2] = ex_vert(pb.xyz + n1 * r, n1, pb.w);
    } else {
        (*out)[0] = ex_vert(pa.xyz + n0 * r, n0, pa.w);
        (*out)[1] = ex_vert(pb.xyz + n1 * r, n1, pb.w);
        (*out)[2] = ex_vert(pb.xyz + n0 * r, n0, pb.w);
    }
}

fn glyph_tri(item: u32, k: u32, out: ptr<function, array<ExVert, 3>>) {
    let p = points[item];
    let v = vectors[item].xyz * EX.size.y;
    let l = length(v);
    if (!finite_v(p) || !finite_v(vec4<f32>(v, 0.0)) || !(l > 1e-20)) {
        ex_degenerate(out, select(vec3<f32>(0.0), p.xyz, finite_v(p)));
        return;
    }
    let e = v / l;
    let f = frame_of(e);
    let r = select(0.25 * l, EX.size.x, EX.size.x > 0.0);
    let apex = p.xyz + v;
    let side = k % SIDES;
    let c0 = ring(f, side);
    let c1 = ring(f, side + 1u);
    // normals of the cone surface: the slope is r over the length
    let n0 = normalize(c0 * l + e * r);
    let n1 = normalize(c1 * l + e * r);
    let nm = normalize(normalize(c0 + c1) * l + e * r);
    if (k < SIDES) {
        (*out)[0] = ex_vert(p.xyz + c0 * r, n0, p.w);
        (*out)[1] = ex_vert(p.xyz + c1 * r, n1, p.w);
        (*out)[2] = ex_vert(apex, nm, p.w);
    } else {
        // the disc closing the base, facing backwards
        (*out)[0] = ex_vert(p.xyz, -e, p.w);
        (*out)[1] = ex_vert(p.xyz + c1 * r, -e, p.w);
        (*out)[2] = ex_vert(p.xyz + c0 * r, -e, p.w);
    }
}

fn quad_tri(item: u32, k: u32, out: ptr<function, array<ExVert, 3>>) {
    let p = points[item];
    if (!finite_v(p)) {
        ex_degenerate(out, vec3<f32>(0.0));
        return;
    }
    let R = EX.right.xyz;
    let U = EX.up.xyz;
    let toward = cross(R, U);
    // corners 0..3 of the quad in the order (-,-), (+,-), (+,+), (-,+)
    var sx = array<f32, 4>(-1.0, 1.0, 1.0, -1.0);
    var sy = array<f32, 4>(-1.0, -1.0, 1.0, 1.0);
    var ids = array<u32, 3>(0u, 1u, 2u);
    if (k == 1u) {
        ids = array<u32, 3>(0u, 2u, 3u);
    }
    for (var j = 0u; j < 3u; j++) {
        let c = ids[j];
        let off = R * sx[c] + U * sy[c];
        (*out)[j] = ex_vert(p.xyz + off * EX.size.x, normalize(toward + 0.7 * off), p.w);
    }
}

// Triangle `k` of item `item` of the current kind. Items beyond the count make degenerate triangles.
fn expand_tri(item: u32, k: u32, out: ptr<function, array<ExVert, 3>>) {
    if (item >= EX.kind.y) {
        ex_degenerate(out, vec3<f32>(0.0));
        return;
    }
    switch (EX.kind.x) {
        case 0u: {
            tube_tri(item, k, out);
        }
        case 1u: {
            glyph_tri(item, k, out);
        }
        default: {
            quad_tri(item, k, out);
        }
    }
}
