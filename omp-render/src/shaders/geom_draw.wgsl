// Camera, light and colormap of every geometry shader: the uniform `G` (binding 0) and the colormap table
// (binding 10). The fragment stage of every path reads them, the vertex stages read the matrix. No entry points.
//
// Bindings (group 0): 0 GeoParams (uniform), 10 colormap (256 sRGB colors, uniform).

struct GeoParams {
    mvp: mat4x4<f32>,
    cam: vec4<f32>,      // xyz camera position
    range: vec4<f32>,    // scalar lo, 1 / (hi - lo), displacement scale, largest displacement
    counts: vec4<u32>,   // meshlets, vertices, flags (1 frustum, 2 normal cone, 4 node values in disp.w), 0
    planes: array<vec4<f32>, 6>, // frustum planes, normals pointing inside
    light: vec4<f32>,    // xyz normalized direction towards the key light
    up_s: vec4<f32>,     // xyz precomputed orthonormal studio up vector
    view_dir: vec4<f32>, // xyz precomputed studio view direction
    l_fill: vec4<f32>,   // xyz precomputed studio fill light direction
    l_rim: vec4<f32>,    // xyz precomputed studio rim light direction
    box1: vec4<f32>,     // xyz precomputed softbox 1 reflection lobe direction
    box2: vec4<f32>,     // xyz precomputed softbox 2 reflection lobe direction
}

@group(0) @binding(0) var<uniform> G: GeoParams;
@group(0) @binding(10) var<uniform> lut: array<vec4<f32>, 256>;

// Colormap lookup of a normalized field value, linear between the 256 table entries (the table of the CPU raster:
// the colormap is looked up per pixel, never per vertex).
fn field_color(t_in: f32) -> vec3<f32> {
    let x = clamp(t_in, 0.0, 1.0) * 255.0;
    let i = min(u32(x), 254u);
    return mix(lut[i].xyz, lut[i + 1u].xyz, x - f32(i));
}

fn light_dir() -> vec3<f32> {
    return G.light.xyz;
}

// A base color rides in the w component of the normal as a finite float: top byte 0x3F, then r | g << 8 | b << 16
// (no NaN pattern, so every copy through a float register keeps the bits). 0 means "no color, use the field".
fn unpack_vcolor(w: f32) -> vec4<f32> {
    let b = bitcast<u32>(w);
    if ((b >> 24u) != 0x3Fu) {
        return vec4<f32>(0.0);
    }
    return vec4<f32>(f32(b & 255u), f32((b >> 8u) & 255u), f32((b >> 16u) & 255u), 255.0) / 255.0;
}
