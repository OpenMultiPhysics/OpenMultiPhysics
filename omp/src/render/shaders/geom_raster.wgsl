// GPU raster of a world-space render scene (render/raster.rs). Triangles arrive in world space relative to the eye and are
// projected here (the CPU projection of render/project.rs and the vertex colors it bakes are not needed); spheres and line
// segments are projected on the CPU, which is cheap, and drawn as impostors by the same shaders as the 3D viewer
// (app/view3d_gpu.rs): screen-space quads ray-traced per pixel, antialiased capsules, reversed depth `near / z`.
//
// Shading of a triangle is the one of project.rs (`shade_k`, `shade_mat`) evaluated per vertex; the colormap of a field
// value is looked up per pixel from a 256-entry table. The color of a pixel is
// `base * kk + spec * ((1 - m) + m * (0.35 + 0.65 * base))` with the terms interpolated: for a diffuse surface `spec` is
// 0 and this is `base * kk`.

struct U {
    size: vec2<f32>,       // view size (pixels)
    center: vec2<f32>,     // screen position of the view axis (pixels)
    light: vec4<f32>,      // light direction in camera coordinates
    axr: vec4<f32>,        // camera right, up and forward in world coordinates
    axu: vec4<f32>,
    axf: vec4<f32>,
    focal: f32,
    near: f32,
    px: f32,               // pixels per point of the segment widths
    ortho_scale: f32,      // 0.0 for perspective; > 0.0 for orthographic (pixels per meter)
    ortho_inv_far: f32,    // 1.0 / max_z for linear depth in orthographic mode
    pad0: f32,
    pad1: f32,
    pad2: f32,
};
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<uniform> lut: array<vec4<f32>, 256>;

fn ndc(p: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(p.x / u.size.x * 2.0 - 1.0, 1.0 - p.y / u.size.y * 2.0);
}

fn z_to_depth(z: f32) -> f32 {
    if (u.ortho_scale > 0.0) {
        return clamp(1.0 - z * u.ortho_inv_far, 0.0, 1.0);
    }
    return min(u.near / z, 1.0);
}

fn corner(k: u32) -> vec2<f32> {
    var c = array<vec2<f32>, 6>(vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0), vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0), vec2<f32>(0.0, 1.0));
    return c[k];
}

// ---- triangles: projected here from world coordinates relative to the eye. Perspective: clip w = camera depth (so the
// interpolation is perspective-correct and the clipping at the eye plane is the GPU's), clip z = near, hence depth = near / z.
struct TriOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) base: vec4<f32>,
    @location(1) val: f32,
    @location(2) shade: vec3<f32>,
    @location(3) z: f32,
    @location(4) @interpolate(flat) id: u32,
    @location(5) @interpolate(flat) cm: u32,
};

fn finite_f(v: f32) -> bool {
    return (bitcast<u32>(v) & 0x7f800000u) != 0x7f800000u;
}

// (k, spec, metallic): the factors of a vertex color. `mat.x < 0` is the plain diffuse look of `shade_k` in project.rs.
fn shade_terms(n: vec3<f32>, mat: vec2<f32>, shaded: bool) -> vec3<f32> {
    if (!shaded) {
        return vec3<f32>(1.0, 0.0, 0.0);
    }
    let nn = n * inverseSqrt(max(dot(n, n), 1e-30));
    let d = abs(dot(nn, u.light.xyz));
    if (mat.x < 0.0) {
        return vec3<f32>(0.32 + 0.6 * d + 0.12 * pow(d, 24.0), 0.0, 0.0);
    }
    let m = clamp(mat.x, 0.0, 1.0);
    let r = clamp(mat.y, 0.04, 1.0);
    let gloss = 1.0 - r;
    let e = 4.0 + 96.0 * gloss * gloss;
    let spec = (0.04 + 0.52 * pow(gloss, 1.4)) * (0.55 + 0.45 * m) * pow(d, e);
    let amb = 0.28 - 0.10 * m;
    let diff = (0.64 - 0.14 * m) * d + 0.12 * m * d * d;
    return vec3<f32>(amb + diff, spec, m);
}

fn lut_color(t_in: f32) -> vec3<f32> {
    let x = clamp(t_in, 0.0, 1.0) * 255.0;
    let i = min(u32(x), 254u);
    return mix(lut[i].xyz, lut[i + 1u].xyz, x - f32(i));
}

@vertex
fn tri_vs(
    @location(0) p: vec3<f32>,
    @location(1) n: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) val: f32,
    @location(4) id: u32,
    @location(5) mat: vec2<f32>,
    @location(6) flags: u32,
) -> TriOut {
    var o: TriOut;
    let c = vec3<f32>(dot(p, u.axr.xyz), dot(p, u.axu.xyz), dot(p, u.axf.xyz));
    if (u.ortho_scale > 0.0) {
        let sp = vec2<f32>(u.center.x + c.x * u.ortho_scale, u.center.y - c.y * u.ortho_scale);
        o.pos = vec4<f32>(ndc(sp), 1.0 - c.z * u.ortho_inv_far, 1.0);
    } else {
        o.pos = vec4<f32>((2.0 * u.center.x / u.size.x - 1.0) * c.z + 2.0 * u.focal * c.x / u.size.x, (1.0 - 2.0 * u.center.y / u.size.y) * c.z + 2.0 * u.focal * c.y / u.size.y, u.near, c.z);
    }
    let nc = vec3<f32>(dot(n, u.axr.xyz), dot(n, u.axu.xyz), dot(n, u.axf.xyz));
    o.base = color;
    o.val = select(0.0, val, finite_f(val));
    o.shade = shade_terms(nc, mat, (flags & 1u) != 0u);
    o.z = c.z;
    o.id = id;
    o.cm = select(0u, 1u, finite_f(val));
    return o;
}

fn tri_color(i: TriOut) -> vec3<f32> {
    var base = i.base.rgb;
    if (i.cm != 0u) {
        base = lut_color(i.val);
    }
    return clamp(base * i.shade.x + i.shade.y * ((1.0 - i.shade.z) + i.shade.z * (0.35 + 0.65 * base)), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn tri_fs(i: TriOut) -> @location(0) vec4<f32> {
    return vec4<f32>(tri_color(i), 1.0);
}

// translucent surfaces (slices): alpha-blended over the opaque ones, no depth write
@fragment
fn tri_a_fs(i: TriOut) -> @location(0) vec4<f32> {
    return vec4<f32>(tri_color(i), i.base.a);
}

@fragment
fn tri_id_fs(i: TriOut) -> @location(0) vec2<u32> {
    return vec2<u32>(i.id, bitcast<u32>(i.z));
}

// ---- spheres: screen-space quads, ray-traced per pixel
struct SphOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) ray: vec2<f32>,
    @location(1) @interpolate(flat) c: vec4<f32>,
    @location(2) @interpolate(flat) ax: vec3<f32>,
    @location(3) @interpolate(flat) ay: vec3<f32>,
    @location(4) @interpolate(flat) az: vec3<f32>,
    @location(5) @interpolate(flat) col0: vec3<f32>,
    @location(6) @interpolate(flat) col1: vec3<f32>,
    @location(7) @interpolate(flat) id: u32,
};

@vertex
fn sph_vs(@builtin(vertex_index) vi: u32, @location(0) c: vec4<f32>, @location(1) ax: vec3<f32>, @location(2) ay: vec3<f32>, @location(3) az: vec3<f32>, @location(4) b: vec4<f32>, @location(5) col0: vec4<f32>, @location(6) col1: vec4<f32>, @location(7) id: u32) -> SphOut {
    var o: SphOut;
    let m = vec2<f32>(1.0 / u.px);
    let p = mix(b.xy - m, b.zw + m, corner(vi));
    o.pos = vec4<f32>(ndc(p), 0.0, 1.0);
    if (u.ortho_scale > 0.0) {
        o.ray = vec2<f32>((p.x - u.center.x) / u.ortho_scale, (u.center.y - p.y) / u.ortho_scale);
    } else {
        o.ray = vec2<f32>((p.x - u.center.x) / u.focal, (u.center.y - p.y) / u.focal);
    }
    o.c = c;
    o.ax = ax;
    o.ay = ay;
    o.az = az;
    o.col0 = col0.rgb;
    o.col1 = col1.rgb;
    o.id = id;
    return o;
}

// nearest hit of the view ray (x, y, 1) or parallel ray (x, y, z) in ortho: vector from center (xyz) and depth (w; <= 0: miss)
fn sph_hit(ray: vec2<f32>, c: vec4<f32>) -> vec4<f32> {
    if (u.ortho_scale > 0.0) {
        let dx = ray.x - c.x;
        let dy = ray.y - c.y;
        let h = c.w * c.w - (dx * dx + dy * dy);
        if (h < 0.0) {
            return vec4<f32>(0.0, 0.0, 0.0, -1.0);
        }
        let dt = sqrt(h);
        return vec4<f32>(dx, dy, -dt, c.z - dt);
    }
    let x = ray.x;
    let y = ray.y;
    let a = x * x + y * y + 1.0;
    let k = (x * c.x + y * c.y + c.z) / a;
    let o = vec3<f32>(k * x - c.x, k * y - c.y, k - c.z);
    let h = c.w * c.w - dot(o, o);
    if (h < 0.0) {
        return vec4<f32>(0.0, 0.0, 0.0, -1.0);
    }
    let dt = sqrt(h / a);
    return vec4<f32>(o - dt * vec3<f32>(x, y, 1.0), k - dt);
}

struct SphFrag {
    @builtin(frag_depth) depth: f32,
    @location(0) color: vec4<f32>,
};

@fragment
fn sph_fs(i: SphOut) -> SphFrag {
    let h = sph_hit(i.ray, i.c);
    if (h.w <= 0.0) {
        discard;
    }
    let n = h.xyz;
    let odd = ((dot(n, i.ax) < 0.0) != (dot(n, i.ay) < 0.0)) != (dot(n, i.az) < 0.0);
    let d = min(abs(dot(n, u.light.xyz)) / i.c.w, 1.0);
    let lum = 0.32 + 0.6 * d + 0.12 * pow(d, 24.0);
    var o: SphFrag;
    o.color = vec4<f32>(select(i.col0, i.col1, odd) * lum, 1.0);
    o.depth = z_to_depth(h.w);
    return o;
}

struct SphIdFrag {
    @builtin(frag_depth) depth: f32,
    @location(0) id: vec2<u32>,
};

@fragment
fn sph_id_fs(i: SphOut) -> SphIdFrag {
    let h = sph_hit(i.ray, i.c);
    if (h.w <= 0.0) {
        discard;
    }
    var o: SphIdFrag;
    o.id = vec2<u32>(i.id, bitcast<u32>(h.w));
    o.depth = z_to_depth(h.w);
    return o;
}

// ---- line segments: capsules with antialiased edges, depth-tested (biased towards the camera)
struct SegOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) p: vec2<f32>,
    @location(1) @interpolate(flat) ab: vec4<f32>,
    @location(2) @interpolate(flat) iz: vec2<f32>,
    @location(3) @interpolate(flat) r: f32,
    @location(4) @interpolate(flat) color: vec4<f32>,
    @location(5) @interpolate(flat) id: u32,
};

fn seg_vertex(vi: u32, ab: vec4<f32>, z: vec2<f32>, r_in: f32, color: vec4<f32>, id: u32) -> SegOut {
    var o: SegOut;
    let a = ab.xy * u.px;
    let b = ab.zw * u.px;
    let d = b - a;
    let l = length(d);
    var e = vec2<f32>(1.0, 0.0);
    if (l > 1e-4) {
        e = d / l;
    }
    let nrm = vec2<f32>(-e.y, e.x);
    let rr = r_in + 1.0;
    let uv = corner(vi);
    let p = mix(a - e * rr, b + e * rr, uv.x) + nrm * ((uv.y * 2.0 - 1.0) * rr);
    o.pos = vec4<f32>(ndc(p / u.px), 0.0, 1.0);
    o.p = p;
    o.ab = vec4<f32>(a, b);
    if (u.ortho_scale > 0.0) {
        o.iz = z;
    } else {
        o.iz = vec2<f32>(1.0 / z.x, 1.0 / z.y);
    }
    o.r = r_in;
    o.color = color;
    o.id = id;
    return o;
}

@vertex
fn seg_vs(@builtin(vertex_index) vi: u32, @location(0) ab: vec4<f32>, @location(1) z: vec2<f32>, @location(2) r: f32, @location(3) color: vec4<f32>, @location(4) id: u32) -> SegOut {
    return seg_vertex(vi, ab, z, r, color, id);
}

@vertex
fn seg_id_vs(@builtin(vertex_index) vi: u32, @location(0) ab: vec4<f32>, @location(1) z: vec2<f32>, @location(2) r: f32, @location(3) color: vec4<f32>, @location(4) id: u32) -> SegOut {
    return seg_vertex(vi, ab, z, r + 2.5 * u.px, color, id);
}

struct SegFrag {
    @builtin(frag_depth) depth: f32,
    @location(0) color: vec4<f32>,
};

@fragment
fn seg_fs(i: SegOut) -> SegFrag {
    let a = i.ab.xy;
    let d = i.ab.zw - a;
    let l2 = dot(d, d);
    var t = 0.0;
    if (l2 > 1e-6) {
        t = clamp(dot(i.p - a, d) / l2, 0.0, 1.0);
    }
    let q = i.p - (a + d * t);
    let cov = clamp(i.r + 0.5 - length(q), 0.0, 1.0);
    if (cov <= 0.0) {
        discard;
    }
    var o: SegFrag;
    if (u.ortho_scale > 0.0) {
        let z = mix(i.iz.x, i.iz.y, t);
        o.depth = clamp(z_to_depth(z) * 1.002, 0.0, 1.0);
    } else {
        o.depth = min(u.near * mix(i.iz.x, i.iz.y, t) * 1.002, 1.0);
    }
    o.color = vec4<f32>(i.color.rgb, i.color.a * cov);
    return o;
}

@fragment
fn seg_id_fs(i: SegOut) -> SphIdFrag {
    if (i.id == 0xFFFFFFFFu) {
        discard;
    }
    let a = i.ab.xy;
    let d = i.ab.zw - a;
    let l2 = dot(d, d);
    var t = 0.0;
    if (l2 > 1e-6) {
        t = clamp(dot(i.p - a, d) / l2, 0.0, 1.0);
    }
    let q = i.p - (a + d * t);
    let cov = clamp(i.r + 0.5 - length(q), 0.0, 1.0);
    if (cov <= 0.0) {
        discard;
    }
    var o: SphIdFrag;
    let z = select(1.0 / max(mix(i.iz.x, i.iz.y, t), 1e-9), mix(i.iz.x, i.iz.y, t), u.ortho_scale > 0.0);
    o.id = vec2<u32>(i.id, bitcast<u32>(z));
    if (u.ortho_scale > 0.0) {
        o.depth = clamp(z_to_depth(z) * 1.003, 0.0, 1.0);
    } else {
        o.depth = min(u.near * mix(i.iz.x, i.iz.y, t) * 1.003, 1.0);
    }
    return o;
}
