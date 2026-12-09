// Full-screen copy of a live render to the output texture: the display-encoded, premultiplied image of the denoiser (a storage
// buffer, `fs_buf`) or of the GPU raster (a texture, `fs_tex`), bilinearly resampled when the render ran at a lower resolution.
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
    let lo = c / 12.92;
    let hi = pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

fn texel(x: i32, y: i32) -> vec4<f32> {
    return fetch(clamp(x, 0, i32(bl.size.x) - 1), clamp(y, 0, i32(bl.size.y) - 1));
}

fn shade(pos: vec4<f32>) -> vec4<f32> {
    let c = pos.xy * (bl.size.xy / bl.size.zw) - vec2<f32>(0.5);
    let x0 = floor(c.x);
    let y0 = floor(c.y);
    let tx = c.x - x0;
    let ty = c.y - y0;
    let ix = i32(x0);
    let iy = i32(y0);
    let top = mix(texel(ix, iy), texel(ix + 1, iy), tx);
    let bottom = mix(texel(ix, iy + 1), texel(ix + 1, iy + 1), tx);
    var o = mix(top, bottom, ty);
    if (bl.misc.x > 0.5) {
        o = vec4<f32>(srgb_to_linear(o.rgb), o.a);
    }
    return o;
}
