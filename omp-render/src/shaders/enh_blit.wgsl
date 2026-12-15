// Full-screen copy of a live render to the output texture: the display-encoded, premultiplied image of the denoiser (a storage
// buffer, `fs_buf`) or of the GPU raster (a texture, `fs_tex`). At 1:1 scale, copies exact texels with zero blur; when the source
// runs at a lower resolution, upscales with an edge-adaptive 4x4 directional Lanczos2 filter (classical structure-tensor edge
// orientation + elliptical Lanczos2 kernel + local neighborhood anti-ringing clamp).
// A target with an sRGB format encodes on write, so the value is decoded first (the stored result is the same bytes).

struct Blit {
    size: vec4<f32>,    // source width, height, target width, height
    misc: vec4<f32>,    // x: 1 when the target format is sRGB
}
@group(0) @binding(0) var<uniform> bl: Blit;

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    var p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    return vec4<f32>(p[vi], 0.0, 1.0);
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let x = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = x / 12.92;
    let hi = pow((x + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, x <= vec3<f32>(0.04045));
}

fn texel(x: i32, y: i32) -> vec4<f32> {
    return fetch(clamp(x, 0, i32(bl.size.x) - 1), clamp(y, 0, i32(bl.size.y) - 1));
}

fn edge_luma(c: vec4<f32>) -> f32 {
    return dot(c.rgb, vec3<f32>(0.2126, 0.7152, 0.0722)) + 0.25 * c.a;
}

fn lanczos2(r: f32) -> f32 {
    if (r >= 2.0) {
        return 0.0;
    }
    if (r < 1.0e-4) {
        return 1.0;
    }
    let x = 3.14159265 * r;
    let hx = 0.5 * x;
    return (sin(x) / x) * (sin(hx) / hx);
}

fn upscale_lanczos2(pos: vec2<f32>) -> vec4<f32> {
    let c = pos * (bl.size.xy / bl.size.zw) - vec2<f32>(0.5);
    let f = floor(c);
    let tx = c.x - f.x;
    let ty = c.y - f.y;
    let ix = i32(f.x);
    let iy = i32(f.y);

    // Fetch 4x4 neighborhood around (ix, iy): row = dy + 1, col = dx + 1.
    var s: array<vec4<f32>, 16>;
    var l: array<f32, 16>;
    for (var row = 0; row < 4; row = row + 1) {
        for (var col = 0; col < 4; col = col + 1) {
            let v = texel(ix + col - 1, iy + row - 1);
            let idx = row * 4 + col;
            s[idx] = v;
            l[idx] = edge_luma(v);
        }
    }

    // Bilinearly weighted structure tensor over the 4 enclosing texels (0,0), (1,0), (0,1), (1,1).
    let w00 = (1.0 - tx) * (1.0 - ty);
    let w10 = tx * (1.0 - ty);
    let w01 = (1.0 - tx) * ty;
    let w11 = tx * ty;

    let gx00 = 0.5 * (l[6] - l[4]);
    let gy00 = 0.5 * (l[9] - l[1]);
    let gx10 = 0.5 * (l[7] - l[5]);
    let gy10 = 0.5 * (l[10] - l[2]);
    let gx01 = 0.5 * (l[10] - l[8]);
    let gy01 = 0.5 * (l[13] - l[5]);
    let gx11 = 0.5 * (l[11] - l[9]);
    let gy11 = 0.5 * (l[14] - l[6]);

    let jxx = w00 * gx00 * gx00 + w10 * gx10 * gx10 + w01 * gx01 * gx01 + w11 * gx11 * gx11;
    let jyy = w00 * gy00 * gy00 + w10 * gy10 * gy10 + w01 * gy01 * gy01 + w11 * gy11 * gy11;
    let jxy = w00 * gx00 * gy00 + w10 * gx10 * gy10 + w01 * gx01 * gy01 + w11 * gx11 * gy11;

    let tr = jxx + jyy;
    let diff = jxx - jyy;
    let disc = sqrt(max(diff * diff + 4.0 * jxy * jxy, 0.0));
    let lam1 = 0.5 * (tr + disc);
    let lam2 = 0.5 * (tr - disc);

    let coherence = (lam1 - lam2) / max(lam1 + lam2 + 1.0e-5, 1.0e-5);
    let strength = smoothstep(0.0004, 0.015, lam1);
    let aniso = clamp(coherence * strength, 0.0, 1.0);

    var grad_dir = vec2<f32>(1.0, 0.0);
    if (disc > 1.0e-7) {
        let ang = 0.5 * atan2(2.0 * jxy, diff);
        grad_dir = vec2<f32>(cos(ang), sin(ang));
    }
    let tang_dir = vec2<f32>(-grad_dir.y, grad_dir.x);

    // Elliptical Lanczos2: tighter across the edge for sharpness, slightly elongated along the edge to suppress jaggies.
    let sg = 1.0 + 0.5 * aniso;
    let st = 1.0 - 0.3 * aniso;

    var acc = vec4<f32>(0.0);
    var wsum = 0.0;
    for (var row = 0; row < 4; row = row + 1) {
        let dy = f32(row - 1) - ty;
        for (var col = 0; col < 4; col = col + 1) {
            let dx = f32(col - 1) - tx;
            let d = vec2<f32>(dx, dy);
            let ug = dot(d, grad_dir) * sg;
            let ut = dot(d, tang_dir) * st;
            let w = lanczos2(sqrt(ug * ug + ut * ut));
            acc += s[row * 4 + col] * w;
            wsum += w;
        }
    }

    let bilin = w00 * s[5] + w10 * s[6] + w01 * s[9] + w11 * s[10];
    var o = select(bilin, acc / wsum, wsum > 1.0e-4);

    // Local 3x3 min/max neighborhood anti-ringing clamp centered on the nearest source texel, tightened toward
    // the enclosing 2x2 cell near contrast edges to eliminate step-edge overshoot/undershoot halos.
    let rx = select(0, 1, tx >= 0.5);
    let ry = select(0, 1, ty >= 0.5);
    var min3 = vec4<f32>(1.0e9);
    var max3 = vec4<f32>(-1.0e9);
    for (var r = 0; r < 3; r = r + 1) {
        for (var q = 0; q < 3; q = q + 1) {
            let v = s[(ry + r) * 4 + (rx + q)];
            min3 = min(min3, v);
            max3 = max(max3, v);
        }
    }
    let min4 = min(min(s[5], s[6]), min(s[9], s[10]));
    let max4 = max(max(s[5], s[6]), max(s[9], s[10]));
    let span3 = max3 - min3;
    let edge_tight = smoothstep(0.01, 0.08, edge_luma(span3));
    let lo = mix(min3, min4, edge_tight);
    let hi = mix(max3, max4, edge_tight);
    o = clamp(o, lo, hi);

    let a = clamp(o.a, 0.0, 1.0);
    return vec4<f32>(clamp(o.rgb, vec3<f32>(0.0), vec3<f32>(a)), a);
}

fn shade(pos: vec4<f32>) -> vec4<f32> {
    var o: vec4<f32>;
    if (abs(bl.size.x - bl.size.z) < 0.5 && abs(bl.size.y - bl.size.w) < 0.5) {
        o = texel(i32(pos.x), i32(pos.y));
    } else {
        o = upscale_lanczos2(pos.xy);
    }
    if (bl.misc.x > 0.5) {
        o = vec4<f32>(srgb_to_linear(o.rgb), o.a);
    }
    return o;
}
