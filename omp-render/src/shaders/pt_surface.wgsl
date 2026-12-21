// Surface description at a hit: position, normals, albedo (the colormap looked up per hit from the interpolated field value),
// material.

struct Mat {
    kind: u32,        // 0 standard (Lambert + GGX, optional transmission and emission), 1 smooth dielectric, 2 emissive
    metallic: f32,
    rough: f32,       // perceptual roughness
    spec: bool,       // false: Lambert only
    ior: f32,
    emit: vec3<f32>,  // emitted radiance (kind 2; kind 0: added to the reflected light, both sides)
    trans: f32,       // kind 0: transmission (fraction of the dielectric part that is a rough dielectric interface)
    tex: vec4<i32>,   // texture layers: base color, normal, roughness / metallic, opacity (-1: none)
    uv_mode: u32,     // 0 mesh UVs else triplanar, 1 triplanar, 2 mesh UVs only
    uv_scale: f32,    // edge of one triplanar tile [m]
    dtab: i32,        // offset of the dielectric albedo tables in data (-1: none)
    diffuse_rough: f32, // EON rough diffuse roughness in [0, 1] (0: exact Lambert)
    edge_tint: vec3<f32>, // F82-tint conductor edge multiplier in [0, 1]^3 (1: exact Schlick)
    bsdf_kind: u32,     // 0: GGX/EON standard, 2: Hapke IMSA particulate regolith BRDF
    hapke_k: f32,       // Hapke porosity correction K(phi) (>= 1.0)
    hapke0: vec4<f32>,  // (w, b, c, b_s0)
    hapke1: vec4<f32>,  // (h_s, b_c0, h_c, theta_p_rad)
}

fn mat_load(id: u32) -> Mat {
    let base = F.offs0.x + id * MAT_STRIDE;
    let m0 = dat4(base);
    let m1 = dat4(base + 4u);
    let m2 = dat4(base + 8u);
    let m3 = dat4(base + 12u);
    let m4 = dat4(base + 16u);
    let m5 = dat4(base + 20u);
    let m6 = dat4(base + 24u);
    let m7 = dat4(base + 28u);
    var m: Mat;
    m.kind = u32(m0.x + 0.5);
    m.metallic = m0.y;
    m.rough = m0.z;
    m.spec = m0.w > 0.5;
    m.ior = m1.x;
    m.emit = m2.xyz;
    m.trans = m2.w;
    m.tex = vec4<i32>(floor(m3 + vec4<f32>(0.5)));
    m.uv_mode = u32(max(m4.x, 0.0) + 0.5);
    m.uv_scale = max(m4.y, 1.0e-9);
    m.dtab = i32(floor(m4.z + 0.5));
    m.bsdf_kind = u32(max(m5.w, 0.0) + 0.5);
    m.diffuse_rough = select(clamp(m4.w, 0.0, 1.0), 0.0, m.bsdf_kind == 2u);
    m.hapke_k = select(1.0, max(m4.w, 1.0), m.bsdf_kind == 2u);
    m.edge_tint = clamp(m5.xyz, vec3<f32>(0.0), vec3<f32>(1.0));
    m.hapke0 = m6;
    m.hapke1 = m7;
    return m;
}

fn mat_textured(m: Mat) -> bool {
    return any(m.tex >= vec4<i32>(0));
}

// 256-entry colormap table (linear RGB), linear interpolation (the table is stored linear).
fn cmap_lookup(u: f32) -> vec3<f32> {
    let x = clamp(u, 0.0, 1.0) * 255.0;
    let i = min(u32(floor(x)), 254u);
    let f = x - f32(i);
    let a = dat4(F.offs0.y + 4u * i).xyz;
    let b = dat4(F.offs0.y + 4u * (i + 1u)).xyz;
    return mix(a, b, f);
}

struct Surf {
    p: vec3<f32>,
    p_shadow: vec3<f32>, // terminator-offset origin for shadow rays (equals p for flat/analytic surfaces)
    ng: vec3<f32>,      // geometric normal, on the side of the incoming ray
    ns: vec3<f32>,      // shading normal, same side
    front: bool,        // the ray arrives from the side the (outward) normal points to
    albedo: vec3<f32>,  // linear; for a colormapped surface the colormap color
    opacity: f32,
    mat: Mat,
    cmap: bool,
    unlit: bool,
    no_shadow: bool,
    val: f32,           // interpolated field value of a colormapped triangle (0 otherwise)
    mat_id: u32,
    obj_id: u32,        // 10-bit component/object hash for temporal/spatial denoiser separation
}

// ---------------------------------------------------------------------------------------------------- textures

// Where a textured hit is: position in the object frame [m] (body frame of a rigid body, undeformed position of a mesh), the mesh's
// texture coordinates, and the rotation from the object frame to render space (normals).
struct TexIn {
    po: vec3<f32>,
    uv: vec2<f32>,
    has_uv: bool,
    rot: mat3x3<f32>,
    // tangent and bitangent of the mesh's UVs in render space (zero when the UVs are degenerate)
    tu: vec3<f32>,
    tv: vec3<f32>,
}

fn tex_at(layer: i32, uv: vec2<f32>) -> vec4<f32> {
    return textureSampleLevel(tex_layers, tex_samp, uv, layer, 0.0);
}

// Triplanar lookup (box mapping blended by the object-space normal; Golus 2017): projections along x, y, z with the coordinates
// (z, y), (x, z), (x, y), the u axis mirrored on the negative sides so that the texture is not mirrored.
struct Tri3 {
    ux: vec2<f32>,
    uy: vec2<f32>,
    uz: vec2<f32>,
    w: vec3<f32>,
    sg: vec3<f32>,
}

fn tri3_make(p: vec3<f32>, n: vec3<f32>) -> Tri3 {
    var t: Tri3;
    t.sg = select(vec3<f32>(-1.0), vec3<f32>(1.0), n >= vec3<f32>(0.0));
    var w = pow(abs(n), vec3<f32>(4.0));
    w = w / max(w.x + w.y + w.z, 1.0e-20);
    t.w = w;
    t.ux = vec2<f32>(p.z * t.sg.x, p.y);
    t.uy = vec2<f32>(p.x * t.sg.y, p.z);
    t.uz = vec2<f32>(-p.x * t.sg.z, p.y);
    return t;
}

fn tri3_at(layer: i32, t: Tri3) -> vec4<f32> {
    var c = vec4<f32>(0.0);
    if (t.w.x > 0.0) {
        c += t.w.x * tex_at(layer, t.ux);
    }
    if (t.w.y > 0.0) {
        c += t.w.y * tex_at(layer, t.uy);
    }
    if (t.w.z > 0.0) {
        c += t.w.z * tex_at(layer, t.uz);
    }
    return c;
}

// A map at the hit: the mesh's UVs or the triplanar blend.
fn map_at(layer: i32, t: Tri3, uv: vec2<f32>, use_uv: bool) -> vec4<f32> {
    if (use_uv) {
        return tex_at(layer, uv);
    }
    return tri3_at(layer, t);
}

// Triplanar normal mapping with the whiteout blend (Golus 2017, "Normal Mapping for a Triplanar Shader"): the tangent-space normal
// of each projection is combined with the surface normal swizzled into that projection, then swizzled back and blended. In and out:
// object space, unit.
fn tri3_normal(layer: i32, t: Tri3, n: vec3<f32>) -> vec3<f32> {
    var tx = tex_at(layer, t.ux).xyz * 2.0 - vec3<f32>(1.0);
    var ty = tex_at(layer, t.uy).xyz * 2.0 - vec3<f32>(1.0);
    var tz = tex_at(layer, t.uz).xyz * 2.0 - vec3<f32>(1.0);
    tx.x *= t.sg.x;
    ty.x *= t.sg.y;
    tz.x *= -t.sg.z;
    let nx = vec3<f32>(tx.xy + n.zy, abs(tx.z) * n.x);
    let ny = vec3<f32>(ty.xy + n.xz, abs(ty.z) * n.y);
    let nz = vec3<f32>(tz.xy + n.xy, abs(tz.z) * n.z);
    let b = nx.zyx * t.w.x + ny.xzy * t.w.y + nz.xyz * t.w.z;
    let l = length(b);
    return select(n, b / l, l > 1.0e-12);
}

// The textures of the surface's material at the hit: base color (sRGB, times the primitive's color; its alpha multiplies the
// opacity), roughness / metallic (glTF packing: G, B; times the material's factors), opacity (R) and the normal map (tangent
// space, +y up).
fn apply_textures(s: ptr<function, Surf>, ti: TexIn) {
    let m = (*s).mat;
    var use_uv = false;
    if (m.uv_mode == 2u) {
        if (!ti.has_uv) {
            return; // UVs only, and the mesh has none
        }
        use_uv = true;
    } else if (m.uv_mode == 0u && ti.has_uv) {
        use_uv = true;
    }
    let n_w = (*s).ns;
    let n_o = transpose(ti.rot) * n_w;
    let t3 = tri3_make(ti.po / m.uv_scale, n_o);
    if (m.tex.x >= 0) {
        let c = map_at(m.tex.x, t3, ti.uv, use_uv);
        (*s).albedo = (*s).albedo * srgb_to_linear(clamp(c.xyz, vec3<f32>(0.0), vec3<f32>(1.0)));
        (*s).opacity = (*s).opacity * c.w;
    }
    if (m.tex.z >= 0) {
        let c = map_at(m.tex.z, t3, ti.uv, use_uv);
        (*s).mat.rough = clamp(m.rough * c.y, 0.0, 1.0);
        (*s).mat.metallic = clamp(m.metallic * c.z, 0.0, 1.0);
    }
    if (m.tex.w >= 0) {
        let c = map_at(m.tex.w, t3, ti.uv, use_uv);
        (*s).opacity = (*s).opacity * c.x;
    }
    if (m.tex.y >= 0) {
        var n = n_w;
        if (use_uv) {
            // tangent frame of the UVs (Gram-Schmidt against the shading normal), the bitangent's handedness kept
            let t0 = ti.tu - dot(ti.tu, n_w) * n_w;
            let lt = length(t0);
            if (lt > 1.0e-12) {
                let t = t0 / lt;
                let b = cross(n_w, t) * select(-1.0, 1.0, dot(cross(n_w, t), ti.tv) >= 0.0);
                let tn = tex_at(m.tex.y, ti.uv).xyz * 2.0 - vec3<f32>(1.0);
                let nn = tn.x * t + tn.y * b + tn.z * n_w;
                let l = length(nn);
                n = select(n_w, nn / l, l > 1.0e-12);
            }
        } else {
            n = ti.rot * tri3_normal(m.tex.y, t3, n_o);
        }
        // the shading normal stays on the side of the geometric normal
        (*s).ns = select(n_w, n, dot(n, (*s).ng) > 1.0e-4);
    }
}

// Rotation from the object frame to render space from a triangle's corners in both (exact for a rigid motion; the local
// deformation for a deformed mesh): orthonormal frames of the two triangles (first edge, in-plane normal, face normal).
fn tri_rot(e1w: vec3<f32>, e2w: vec3<f32>, e1o: vec3<f32>, e2o: vec3<f32>) -> mat3x3<f32> {
    let nw = cross(e1w, e2w);
    let no = cross(e1o, e2o);
    if (dot(nw, nw) < 1.0e-30 || dot(no, no) < 1.0e-30 || dot(e1w, e1w) < 1.0e-30 || dot(e1o, e1o) < 1.0e-30) {
        return mat3x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0));
    }
    let zw = normalize(nw);
    let xw = normalize(e1w);
    let zo = normalize(no);
    let xo = normalize(e1o);
    let fw = mat3x3<f32>(xw, cross(zw, xw), zw);
    let fo = mat3x3<f32>(xo, cross(zo, xo), zo);
    return fw * transpose(fo);
}

fn fetch_surface(h: Hit, o: vec3<f32>, d: vec3<f32>) -> Surf {
    var s: Surf;
    var mat_id = 0u;
    s.cmap = false;
    s.unlit = false;
    s.no_shadow = false;
    s.val = 0.0;
    s.obj_id = 0u;
    var ti: TexIn;
    var has_tex = false;
    if (h.kind == KIND_TRI) {
        let tr = tris[h.prim];
        let base = 4u * tr.i0;
        let a0 = vattr[base];
        let a1 = vattr[base + 1u];
        let a2 = vattr[base + 2u];
        let pk = vattr[base + 3u];
        s.p = h.b.x * tr.v0 + h.b.y * tr.v1 + h.b.z * tr.v2;
        var ngr = cross(tr.v1 - tr.v0, tr.v2 - tr.v0);
        ngr = ngr / max(length(ngr), 1e-30);
        let raw0 = bitcast<vec3<f32>>(a0.xyz);
        let raw1 = bitcast<vec3<f32>>(a1.xyz);
        let raw2 = bitcast<vec3<f32>>(a2.xyz);
        var nsr = h.b.x * raw0 + h.b.y * raw1 + h.b.z * raw2;
        let nl = length(nsr);
        nsr = select(ngr, nsr / max(nl, 1e-30), nl > 1e-6);
        s.front = dot(d, nsr) < 0.0;
        s.ng = select(-ngr, ngr, dot(ngr, d) < 0.0);
        let flip_n = select(-1.0, 1.0, dot(nsr, s.ng) >= 0.0);
        s.ns = flip_n * nsr;
        s.p_shadow = s.p;
        if (dot(s.ns, s.ng) < 0.9999) {
            let l0 = length(raw0);
            let l1 = length(raw1);
            let l2 = length(raw2);
            let n0 = select(s.ng, flip_n * (raw0 / max(l0, 1e-30)), l0 > 1e-6);
            let n1 = select(s.ng, flip_n * (raw1 / max(l1, 1e-30)), l1 > 1e-6);
            let n2 = select(s.ng, flip_n * (raw2 / max(l2, 1e-30)), l2 > 1e-6);
            s.p_shadow = shadow_terminator_offset(s.p, tr.v0, tr.v1, tr.v2, n0, n1, n2, h.b, s.ng);
        }
        let pmeta = pk.w;
        mat_id = pmeta & 0xffffu;
        s.obj_id = (pmeta >> 22u) & 0x3ffu;
        s.cmap = ((pmeta >> 16u) & 1u) != 0u;
        s.unlit = ((pmeta >> 17u) & 1u) != 0u;
        s.no_shadow = ((pmeta >> 21u) & 1u) != 0u;
        let c0 = unpack_rgba(pk.x);
        var rgb = srgb_to_linear(c0.xyz);
        var alpha = c0.w;
        if (pk.y != pk.x || pk.z != pk.x) {
            let c1 = unpack_rgba(pk.y);
            let c2 = unpack_rgba(pk.z);
            rgb = h.b.x * rgb + h.b.y * srgb_to_linear(c1.xyz) + h.b.z * srgb_to_linear(c2.xyz);
            alpha = h.b.x * c0.w + h.b.y * c1.w + h.b.z * c2.w;
        }
        s.albedo = rgb;
        s.opacity = alpha;
        if (s.cmap) {
            let val = h.b.x * bitcast<f32>(a0.w) + h.b.y * bitcast<f32>(a1.w) + h.b.z * bitcast<f32>(a2.w);
            s.val = val;
            s.albedo = cmap_lookup(val);
        } else if (((pmeta >> 20u) & 1u) != 0u && F.texp.x != NONE) {
            // texture record: object-frame corners [m], UVs, UV flag
            let rb = F.texp.x + TEX_REC * a0.w;
            let po0 = vec3<f32>(data[rb], data[rb + 1u], data[rb + 2u]);
            let po1 = vec3<f32>(data[rb + 3u], data[rb + 4u], data[rb + 5u]);
            let po2 = vec3<f32>(data[rb + 6u], data[rb + 7u], data[rb + 8u]);
            let uv0 = vec2<f32>(data[rb + 9u], data[rb + 10u]);
            let uv1 = vec2<f32>(data[rb + 11u], data[rb + 12u]);
            let uv2 = vec2<f32>(data[rb + 13u], data[rb + 14u]);
            ti.po = h.b.x * po0 + h.b.y * po1 + h.b.z * po2;
            ti.uv = h.b.x * uv0 + h.b.y * uv1 + h.b.z * uv2;
            ti.has_uv = data[rb + 15u] > 0.5;
            let e1w = tr.v1 - tr.v0;
            let e2w = tr.v2 - tr.v0;
            ti.rot = tri_rot(e1w, e2w, po1 - po0, po2 - po0);
            let du1 = uv1 - uv0;
            let du2 = uv2 - uv0;
            let det = du1.x * du2.y - du1.y * du2.x;
            ti.tu = vec3<f32>(0.0);
            ti.tv = vec3<f32>(0.0);
            if (abs(det) > 1.0e-20) {
                ti.tu = (e1w * du2.y - e2w * du1.y) / det;
                ti.tv = (e2w * du1.x - e1w * du2.x) / det;
            }
            has_tex = true;
        }
    } else if (h.kind == KIND_SPHERE) {
        let b = F.roots.w + 3u * h.prim;
        let cr = prims[b];
        let q = prims[b + 1u];
        let pk = vattr[F.roots2.z + h.prim]; // u32 words (rgba0, rgba1, material) of the sphere
        let nout = normalize(o + h.t * d - cr.xyz);
        s.p = cr.xyz + nout * cr.w; // projected back onto the sphere
        s.p_shadow = s.p;
        s.front = dot(d, nout) < 0.0;
        s.ng = select(-nout, nout, s.front);
        s.ns = s.ng;
        mat_id = pk.z & 0xffffu;
        // octant bands of the body frame (the rotation of a particle shows)
        let qc = vec4<f32>(q.x, -q.y, -q.z, -q.w);
        let vb = quat_rot(qc, nout);
        let odd = (select(0u, 1u, vb.x < 0.0) ^ select(0u, 1u, vb.y < 0.0) ^ select(0u, 1u, vb.z < 0.0)) != 0u;
        let c = unpack_rgba(select(pk.x, pk.y, odd));
        s.albedo = srgb_to_linear(c.xyz);
        s.opacity = c.w;
        // a textured sphere: the body frame from its rotation, no octant bands
        ti.po = quat_rot(qc, s.p - cr.xyz) * F.stage2.x;
        ti.has_uv = false;
        ti.uv = vec2<f32>(0.0);
        ti.rot = mat3x3<f32>(quat_rot(q, vec3<f32>(1.0, 0.0, 0.0)), quat_rot(q, vec3<f32>(0.0, 1.0, 0.0)), quat_rot(q, vec3<f32>(0.0, 0.0, 1.0)));
        ti.tu = vec3<f32>(0.0);
        ti.tv = vec3<f32>(0.0);
        has_tex = true;
        if (mat_textured(mat_load(mat_id))) {
            let c0 = unpack_rgba(pk.x);
            s.albedo = srgb_to_linear(c0.xyz);
            s.opacity = c0.w;
        }
    } else if (h.kind == KIND_GROUND) {
        // the ground plane: grey Lambert (pt_main.wgsl, intersect_all)
        s.p = o + h.t * d;
        s.p.z = F.stage.y;
        s.p_shadow = s.p;
        s.front = d.z < 0.0;
        s.ng = vec3<f32>(0.0, 0.0, select(-1.0, 1.0, d.z < 0.0));
        s.ns = s.ng;
        s.albedo = vec3<f32>(F.stage.z);
        s.opacity = 1.0;
        var m: Mat;
        m.kind = 0u;
        m.metallic = 0.0;
        m.rough = 1.0;
        m.spec = false;
        m.ior = 1.5;
        m.emit = vec3<f32>(0.0);
        m.trans = 0.0;
        m.tex = vec4<i32>(-1);
        m.uv_mode = 0u;
        m.uv_scale = 1.0;
        m.dtab = -1;
        m.diffuse_rough = 0.0;
        m.edge_tint = vec3<f32>(1.0);
        m.bsdf_kind = 0u;
        m.hapke_k = 1.0;
        m.hapke0 = vec4<f32>(0.0);
        m.hapke1 = vec4<f32>(0.0);
        s.mat = m;
        s.mat_id = 0xffffu;
        s.obj_id = 0u;
        return s;
    } else {
        let b = F.roots2.x + 3u * h.prim;
        let pa = prims[b];
        let pb = prims[b + 1u];
        let pk = vattr[F.roots2.z + F.roots2.y + h.prim]; // u32 words (rgba, 0, material) of the capsule
        let p0 = o + h.t * d;
        let nout = normalize(capsule_normal(p0, pa.xyz, pb.xyz, pa.w));
        let ba = pb.xyz - pa.xyz;
        let k = clamp(dot(p0 - pa.xyz, ba) / max(dot(ba, ba), 1e-30), 0.0, 1.0);
        s.p = pa.xyz + k * ba + nout * pa.w;
        s.p_shadow = s.p;
        s.front = dot(d, nout) < 0.0;
        s.ng = select(-nout, nout, s.front);
        s.ns = s.ng;
        mat_id = pk.z & 0xffffu;
        let c = unpack_rgba(pk.x);
        s.albedo = srgb_to_linear(c.xyz);
        s.opacity = c.w;
    }
    s.mat = mat_load(mat_id);
    s.mat_id = mat_id;
    if (has_tex && !s.cmap && mat_textured(s.mat)) {
        apply_textures(&s, ti);
    }
    return s;
}
