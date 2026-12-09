// Fragment stage shared by every geometry path: the viewer's two-sided diffuse + highlight shading from the interpolated
// normal, and the field colormap looked up per pixel from the interpolated, normalized scalar. A vertex color (alpha 1)
// replaces the field color. Needs `field_color` and `light_dir` (geom_draw.wgsl).

struct FsIn {
    @location(0) nrm: vec3<f32>,
    @location(1) t: f32,
    @location(2) col: vec4<f32>,
}

// A zero normal marks an unshaded surface (final colors).
fn shade_k(n: vec3<f32>, l: vec3<f32>) -> f32 {
    if (dot(n, n) < 1e-12) {
        return 1.0;
    }
    let d = abs(dot(normalize(n), l));
    return 0.32 + 0.6 * d + 0.12 * pow(d, 24.0);
}

@fragment
fn fs_main(in: FsIn) -> @location(0) vec4<f32> {
    let base = select(field_color(in.t), in.col.rgb, in.col.a > 0.5);
    return vec4<f32>(clamp(base * shade_k(in.nrm, light_dir()), vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
