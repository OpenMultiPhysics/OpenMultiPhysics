// GPU raster of a world-space render scene (render/raster.rs). Triangles arrive in world space relative to the eye and are
// projected here (the CPU projection of render/project.rs and the vertex colors it bakes are not needed); spheres and line
// segments are projected on the CPU, which is cheap, and drawn as impostors by the same shaders as the 3D viewer
// (app/view3d_gpu.rs): screen-space quads ray-traced per pixel, antialiased capsules, reversed depth `near / z`.
//
// Triangle normals and camera-space view positions are interpolated to the fragment stage and shaded per pixel in linear
// space: standard materials use 3-point studio + hemisphere/softbox IBL + GGX specular with Wrensch Minimal AgX highlight
// roll-off; colormapped scalar fields use neutral achromatic linear shading with sRGB OETF to preserve legend fidelity;
// unlit surfaces pass through unchanged.

struct U {
    size: vec2<f32>,       // view size (pixels)
    center: vec2<f32>,     // screen position of the view axis (pixels)
    light: vec4<f32>,      // unit key light direction in camera coordinates
    l_fill: vec4<f32>,     // unit fill light direction in camera coordinates
    l_rim: vec4<f32>,      // unit rim light direction in camera coordinates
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

const INV_PI: f32 = 0.318309886;
const STUDIO_BOX1: vec3<f32> = vec3<f32>(-0.28061804, 0.84185412, -0.46101535);
const STUDIO_BOX2: vec3<f32> = vec3<f32>(0.86803708, 0.43401854, -0.24112141);

// AgX view transform (Sobotka's AgX, minimal polynomial fit of "Minimal AgX" by Benjamin Wrensch,
// MIT License, Copyright (c) 2024 Missing Deadlines (Benjamin Wrensch), see THIRD_PARTY_NOTICES.md; Rec. 2020 variant).
const AGX_SRGB_TO_2020 = mat3x3<f32>(
    vec3<f32>(0.6274039, 0.06909729, 0.01639144),
    vec3<f32>(0.32928304, 0.9195404, 0.08801331),
    vec3<f32>(0.04331307, 0.011362316, 0.89559525),
);
const AGX_2020_TO_SRGB = mat3x3<f32>(
    vec3<f32>(1.660491, -0.12455047, -0.018150763),
    vec3<f32>(-0.5876411, 1.1328999, -0.1005789),
    vec3<f32>(-0.07284986, -0.008349423, 1.1187297),
);
const AGX_INSET = mat3x3<f32>(
    vec3<f32>(0.85662715, 0.13731897, 0.11189821),
    vec3<f32>(0.09512124, 0.76124197, 0.07679942),
    vec3<f32>(0.048251606, 0.10143904, 0.8113024),
);
const AGX_OUTSET = mat3x3<f32>(
    vec3<f32>(1.1271006, -0.14132977, -0.14132977),
    vec3<f32>(-0.11060664, 1.1578237, -0.11060664),
    vec3<f32>(-0.01649394, -0.01649394, 1.2519364),
);

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let x = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = x / 12.92;
    let hi = pow((x + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, x <= vec3<f32>(0.04045));
}

fn srgb_oetf(c: vec3<f32>) -> vec3<f32> {
    let x = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = x * 12.92;
    let hi = 1.055 * pow(x, vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
    return select(hi, lo, x <= vec3<f32>(0.0031308));
}

fn agx_tonemap(lin: vec3<f32>, expo: f32) -> vec3<f32> {
    let min_ev = -12.47393;
    let max_ev = 4.026069;
    var c = AGX_INSET * (AGX_SRGB_TO_2020 * max(lin * expo, vec3<f32>(0.0)));
    c = clamp((log2(max(c, vec3<f32>(1.0e-10))) - min_ev) / (max_ev - min_ev), vec3<f32>(0.0), vec3<f32>(1.0));
    let c2 = c * c;
    let c4 = c2 * c2;
    c = 15.5 * c4 * c2 - 40.14 * c4 * c + 31.96 * c4 - 6.868 * c2 * c + 0.4298 * c2 + 0.1191 * c - vec3<f32>(0.00232);
    c = pow(max(AGX_OUTSET * c, vec3<f32>(0.0)), vec3<f32>(2.2));
    return srgb_oetf(AGX_2020_TO_SRGB * c);
}

fn eval_ggx_light(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    ndotv: f32,
    diff_albedo: vec3<f32>,
    f0: vec3<f32>,
    a2: f32,
    radiance: vec3<f32>,
) -> vec3<f32> {
    let ndotl = max(dot(n, l), 0.0);
    if (ndotl <= 0.0) {
        return vec3<f32>(0.0);
    }
    let hv = v + l;
    let h_len2 = dot(hv, hv);
    if (h_len2 < 1.0e-12) {
        return diff_albedo * INV_PI * radiance * ndotl;
    }
    let h = hv * inverseSqrt(h_len2);
    let ndoth = max(dot(n, h), 0.0);
    let vdoth = max(dot(v, h), 0.0);

    let d_denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    let d = a2 * INV_PI / max(d_denom * d_denom, 1.0e-12);

    let gv = ndotl * sqrt(ndotv * ndotv * (1.0 - a2) + a2);
    let gl = ndotv * sqrt(ndotl * ndotl * (1.0 - a2) + a2);
    let vis = 0.5 / max(gv + gl, 1.0e-5);

    let om = 1.0 - vdoth;
    let om2 = om * om;
    let f = f0 + (vec3<f32>(1.0) - f0) * (om2 * om2 * om);

    let kd = vec3<f32>(1.0) - f;
    return (kd * diff_albedo * INV_PI + d * vis * f) * radiance * ndotl;
}

// Per-pixel linear studio PBR shading (3-point + hemisphere/softbox IBL + GGX) with AgX highlight roll-off.
fn shade_studio_pbr(base_srgb: vec3<f32>, n_in: vec3<f32>, v: vec3<f32>, metallic: f32, roughness: f32) -> vec3<f32> {
    let albedo = srgb_to_linear(base_srgb);
    let m = clamp(metallic, 0.0, 1.0);
    let r = clamp(roughness, 0.08, 1.0);
    let a = r * r;
    let a2 = a * a;

    var n = n_in;
    if (dot(n, v) < 0.0) {
        n = -n;
    }
    let ndotv = max(dot(n, v), 1.0e-4);
    let diff_albedo = albedo * (1.0 - m);
    let f0 = mix(vec3<f32>(0.04), albedo, m);

    let l_key = u.light.xyz;
    let l_fill = u.l_fill.xyz;
    let l_rim = u.l_rim.xyz;

    var lin = eval_ggx_light(n, v, l_key, ndotv, diff_albedo, f0, a2, vec3<f32>(2.15, 2.06, 1.94));
    lin += eval_ggx_light(n, v, l_fill, ndotv, diff_albedo, f0, a2, vec3<f32>(0.58, 0.65, 0.78));
    lin += eval_ggx_light(n, v, l_rim, ndotv, diff_albedo, f0, a2, vec3<f32>(0.75, 0.80, 0.90));

    // Diffuse hemisphere IBL (cool studio sky + warm neutral ground)
    let hemi_t = 0.5 * n.y + 0.5;
    let om_v = 1.0 - ndotv;
    let om_v2 = om_v * om_v;
    let f_env = f0 + (max(vec3<f32>(1.0 - r), f0) - f0) * (om_v2 * om_v2 * om_v);
    lin += (vec3<f32>(1.0) - f_env) * diff_albedo * mix(vec3<f32>(0.18, 0.17, 0.16), vec3<f32>(0.42, 0.46, 0.54), hemi_t);

    // Analytical studio softbox environment reflection along R = reflect(-V, N)
    let refl = reflect(-v, n);
    let env_t = smoothstep(-0.35 - 0.55 * r, 0.45 + 0.45 * r, refl.y);
    var env_col = mix(vec3<f32>(0.14, 0.14, 0.15), vec3<f32>(0.62, 0.68, 0.78), env_t);
    let lobe1 = pow(max(dot(refl, STUDIO_BOX1), 0.0), mix(22.0, 2.2, r));
    let lobe2 = pow(max(dot(refl, STUDIO_BOX2), 0.0), mix(14.0, 2.0, r));
    env_col += vec3<f32>(0.90, 0.89, 0.86) * lobe1 * mix(1.0, 0.30, r);
    env_col += vec3<f32>(0.42, 0.48, 0.58) * lobe2 * mix(1.0, 0.32, r);
    lin += env_col * f_env * mix(1.0, 0.45, r * r);

    return agx_tonemap(lin, 1.15);
}

// Data-faithful neutral linear shading for colormapped scalar fields: preserves hue, chroma and legend calibration.
fn shade_colormap_linear(base_srgb: vec3<f32>, n_in: vec3<f32>, v: vec3<f32>) -> vec3<f32> {
    let albedo = srgb_to_linear(base_srgb);
    var n = n_in;
    if (dot(n, v) < 0.0) {
        n = -n;
    }
    let l_key = u.light.xyz;
    let l_fill = u.l_fill.xyz;
    let ndotl_k = max(dot(n, l_key), 0.0);
    let ndotl_f = max(dot(n, l_fill), 0.0);
    let hemi = 0.34 + 0.14 * (0.5 * n.y + 0.5);
    let diff = hemi + 0.58 * ndotl_k + 0.14 * ndotl_f;
    let hv = v + l_key;
    let h = hv * inverseSqrt(max(dot(hv, hv), 1.0e-12));
    let spec = 0.045 * pow(max(dot(n, h), 0.0), 32.0) * ndotl_k;
    return srgb_oetf(albedo * diff + vec3<f32>(spec));
}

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
    @location(2) nc: vec3<f32>,
    @location(3) view_pos: vec3<f32>,
    @location(4) mat: vec2<f32>,
    @location(5) @interpolate(flat) id: u32,
    @location(6) @interpolate(flat) flags: u32, // bit 0: shaded, bit 1: colormapped
};

fn finite_f(v: f32) -> bool {
    return (bitcast<u32>(v) & 0x7f800000u) != 0x7f800000u;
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
    let is_cm = finite_f(val);
    o.base = color;
    o.val = select(0.0, val, is_cm);
    o.nc = nc;
    o.view_pos = c;
    o.mat = mat;
    o.id = id;
    o.flags = (flags & 1u) | select(0u, 2u, is_cm);
    return o;
}

fn tri_color(i: TriOut) -> vec3<f32> {
    let shaded = (i.flags & 1u) != 0u;
    let is_cm = (i.flags & 2u) != 0u;
    let base = select(i.base.rgb, lut_color(i.val), is_cm);
    let n2 = dot(i.nc, i.nc);
    if (!shaded || n2 < 1.0e-12) {
        return clamp(base, vec3<f32>(0.0), vec3<f32>(1.0));
    }
    let n = i.nc * inverseSqrt(n2);
    let vp2 = dot(i.view_pos, i.view_pos);
    let v = select(-i.view_pos * inverseSqrt(max(vp2, 1.0e-12)), vec3<f32>(0.0, 0.0, -1.0), u.ortho_scale > 0.0);
    if (is_cm) {
        return shade_colormap_linear(base, n, v);
    }
    let metallic = select(clamp(i.mat.x, 0.0, 1.0), 0.0, i.mat.x < 0.0);
    let roughness = select(clamp(i.mat.y, 0.08, 1.0), 0.48, i.mat.x < 0.0);
    return shade_studio_pbr(base, n, v, metallic, roughness);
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
    return vec2<u32>(i.id, bitcast<u32>(i.view_pos.z));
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
    let n_raw = h.xyz;
    let odd = ((dot(n_raw, i.ax) < 0.0) != (dot(n_raw, i.ay) < 0.0)) != (dot(n_raw, i.az) < 0.0);
    let n = n_raw * inverseSqrt(max(dot(n_raw, n_raw), 1.0e-12));
    let rv = vec3<f32>(i.ray.x, i.ray.y, 1.0);
    let v = select(-rv * inverseSqrt(dot(rv, rv)), vec3<f32>(0.0, 0.0, -1.0), u.ortho_scale > 0.0);
    var o: SphFrag;
    o.color = vec4<f32>(shade_studio_pbr(select(i.col0, i.col1, odd), n, v, 0.0, 0.42), 1.0);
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
