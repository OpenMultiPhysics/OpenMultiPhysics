// Lights: the sun (a cone, or a delta light) and the environment (uniform, or an equirectangular map importance-sampled
// with a marginal / conditional CDF). Densities are in solid angle and include the light selection probability only where
// stated.

fn has_sun() -> bool {
    return F.sun_rad.w > 0.5 && F.light.x > 0.0;
}

fn has_env() -> bool {
    return F.light.y > 0.0;
}

// Direction -> (u, v) of the equirectangular map: z up, theta = acos(z), phi = atan2(y, x) minus the map's rotation F.stage2.w
// (the map turned counterclockwise about z), wrapped to [0, 2 pi).
fn env_uv(d: vec3<f32>) -> vec2<f32> {
    let theta = acos(clamp(d.z, -1.0, 1.0));
    var phi = atan2(d.y, d.x) - F.stage2.w;
    phi = phi - 2.0 * PI * floor(phi / (2.0 * PI));
    return vec2<f32>(phi / (2.0 * PI), theta / PI);
}

fn env_texel(uv: vec2<f32>) -> vec2<u32> {
    let w = F.env_dims.x;
    let h = F.env_dims.y;
    let j = min(u32(clamp(uv.x, 0.0, 0.99999994) * f32(w)), w - 1u);
    let i = min(u32(clamp(uv.y, 0.0, 0.99999994) * f32(h)), h - 1u);
    return vec2<u32>(j, i);
}

fn env_texel_rgb(j: u32, i: u32) -> vec3<f32> {
    let k = F.offs1.w + 3u * (i * F.env_dims.x + j);
    return vec3<f32>(data[k], data[k + 1u], data[k + 2u]);
}

fn env_bilerp_y_max(uv: vec2<f32>, max_row: u32) -> vec3<f32> {
    let w = F.env_dims.x;
    let h = F.env_dims.y;
    let wf = f32(w);
    let hf = f32(h);
    let x = uv.x * wf - 0.5;
    let y = clamp(uv.y * hf - 0.5, 0.0, f32(max_row));
    let j0_raw = i32(floor(x));
    let wi = i32(w);
    let j0 = u32(((j0_raw % wi) + wi) % wi);
    let j1 = (j0 + 1u) % w;
    let fx = x - floor(x);
    let i0 = min(u32(floor(y)), max_row);
    let i1 = min(i0 + 1u, max_row);
    let fy = y - f32(i0);
    let c00 = env_texel_rgb(j0, i0);
    let c10 = env_texel_rgb(j1, i0);
    let c01 = env_texel_rgb(j0, i1);
    let c11 = env_texel_rgb(j1, i1);
    return mix(mix(c00, c10, fx), mix(c01, c11, fx), fy);
}

// Smooth bilinear lookup at (u, v) in [0, 1]^2 (wrap in u, clamp in v; texel centers at (j+0.5)/w, (i+0.5)/h).
fn env_bilerp(uv: vec2<f32>) -> vec3<f32> {
    return env_bilerp_y_max(uv, F.env_dims.y - 1u);
}

// Upper-hemisphere bilinear lookup for +z ground shadow catching (never leaks lower-hemisphere texels across the horizon).
fn env_lookup_upper(d: vec3<f32>) -> vec3<f32> {
    if (F.env.w < 0.5) {
        return F.env.rgb;
    }
    let half_h = max(F.env_dims.y / 2u, 1u);
    return env_bilerp_y_max(env_uv(d), half_h - 1u) * F.stage2.z;
}

fn env_lookup(d: vec3<f32>) -> vec3<f32> {
    if (F.env.w < 0.5) {
        return F.env.rgb;
    }
    return env_bilerp(env_uv(d)) * F.stage2.z;
}

// Solid-angle density of sampling direction d from the environment (without the light selection probability);
// n is the shading normal (the uniform environment is sampled with the cosine density about it).
fn env_pdf(n: vec3<f32>, d: vec3<f32>) -> f32 {
    if (F.env.w < 0.5) {
        return max(dot(n, d), 0.0) * INV_PI;
    }
    let uv = env_uv(d);
    let sin_t = sin(min(uv.y, 1.0 - uv.y) * PI);
    if (sin_t < 1.0e-6) {
        return 0.0;
    }
    let t = env_texel(uv);
    let w = F.env_dims.x;
    let h = F.env_dims.y;
    let marg = F.offs1.y + t.y;
    let cond = F.offs1.z + t.y * (w + 1u) + t.x;
    let p_row = data[marg + 1u] - data[marg];
    let p_col = data[cond + 1u] - data[cond];
    return f32(w * h) * p_row * p_col / (2.0 * PI * PI * sin_t);
}

struct LightSample {
    wi: vec3<f32>,
    le: vec3<f32>,   // radiance (irradiance for a delta light)
    pdf: f32,        // solid angle, including the selection probability; 0: no sample
    delta: bool,
}

// Index of the last entry <= u in data[off .. off + n] (a CDF with n entries, the first being 0).
fn cdf_search(off: u32, n: u32, u: f32) -> u32 {
    var lo = 0u;
    var hi = n - 1u;
    loop {
        if (hi - lo <= 1u) {
            break;
        }
        let mid = (lo + hi) / 2u;
        if (data[off + mid] <= u) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

fn sample_env(n: vec3<f32>, u: vec2<f32>) -> LightSample {
    var s: LightSample;
    s.delta = false;
    if (F.env.w < 0.5) {
        let wl = cosine_hemisphere(u);
        s.wi = to_world(make_basis(n), wl);
        s.le = F.env.rgb;
        s.pdf = F.light.y * wl.z * INV_PI;
        return s;
    }
    let w = F.env_dims.x;
    let h = F.env_dims.y;
    let i = cdf_search(F.offs1.y, h + 1u, u.x);
    let m0 = data[F.offs1.y + i];
    let m1 = data[F.offs1.y + i + 1u];
    let dv = clamp((u.x - m0) / max(m1 - m0, 1.0e-30), 0.0, 0.99999994);
    let crow = F.offs1.z + i * (w + 1u);
    let j = cdf_search(crow, w + 1u, u.y);
    let c0 = data[crow + j];
    let c1 = data[crow + j + 1u];
    let du = clamp((u.y - c0) / max(c1 - c0, 1.0e-30), 0.0, 0.99999994);
    let uv = vec2<f32>((f32(j) + du) / f32(w), (f32(i) + dv) / f32(h));
    let theta = uv.y * PI;
    let phi = uv.x * 2.0 * PI + F.stage2.w;
    let sin_t = sin(min(uv.y, 1.0 - uv.y) * PI);
    s.wi = vec3<f32>(sin_t * cos(phi), sin_t * sin(phi), cos(theta));
    s.le = env_bilerp(uv) * F.stage2.z;
    if (sin_t < 1.0e-6) {
        s.pdf = 0.0;
    } else {
        s.pdf = F.light.y * f32(w * h) * (m1 - m0) * (c1 - c0) / (2.0 * PI * PI * sin_t);
    }
    return s;
}

// The sun: a cone of half angle delta (h = 1 - cos delta, computed in f64 on the CPU) sampled uniformly, or a delta light.
fn sample_sun(u: vec2<f32>) -> LightSample {
    var s: LightSample;
    let h = F.sun_dir.w;
    let sd = F.sun_dir.xyz;
    s.le = F.sun_rad.rgb;
    if (h <= 0.0) {
        s.wi = sd;
        s.pdf = F.light.x;
        s.delta = true;
        return s;
    }
    let cos_t = 1.0 - u.x * h;
    let sin_t = sqrt(max(u.x * h * (2.0 - u.x * h), 0.0));
    let phi = 2.0 * PI * u.y;
    s.wi = to_world(make_basis(sd), vec3<f32>(sin_t * cos(phi), sin_t * sin(phi), cos_t));
    s.pdf = F.light.x / (2.0 * PI * h);
    s.delta = false;
    return s;
}

// Selection probability times cone density of the sun (for the MIS weight of a BSDF ray that hits the disc).
fn sun_pdf() -> f32 {
    return F.light.x / (2.0 * PI * F.sun_dir.w);
}

// Whether the direction d is inside the sun's disc: |d - w_s|^2 / 2 <= h (precise for small angles).
fn in_sun_disc(d: vec3<f32>) -> bool {
    let dd = d - F.sun_dir.xyz;
    return 0.5 * dot(dd, dd) <= F.sun_dir.w;
}
