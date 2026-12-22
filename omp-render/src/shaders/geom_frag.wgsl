// Fragment stage shared by every geometry path (CPU, CX, MS, expand, isosurface): per-pixel linear shading from the
// interpolated world normal, and per-pixel colormap lookup from the interpolated, normalized scalar. A vertex color
// (alpha > 0.5) replaces the field color and receives linear 3-point studio PBR + hemisphere/softbox IBL + Wrensch
// Minimal AgX highlight roll-off; colormapped scalar fields receive neutral achromatic linear shading to preserve
// legend fidelity; a zero normal marks an unshaded surface. Needs `field_color` and `light_dir` (geom_draw.wgsl).

struct FsIn {
    @location(0) nrm: vec3<f32>,
    @location(1) t: f32,
    @location(2) col: vec4<f32>,
}

// Shared sRGB, AgX, and GGX helpers are prepended from `shading_common.wgsl`.

@fragment
fn fs_main(in: FsIn) -> @location(0) vec4<f32> {
    let is_mat = in.col.a > 0.5;
    let base = select(field_color(in.t), in.col.rgb, is_mat);
    let n2 = dot(in.nrm, in.nrm);
    if (n2 < 1.0e-12) {
        return vec4<f32>(clamp(base, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    }

    let l_key = G.light.xyz;
    let up_s = G.up_s.xyz;
    let v = G.view_dir.xyz;
    let l_fill = G.l_fill.xyz;
    let l_rim = G.l_rim.xyz;

    var n = in.nrm * inverseSqrt(n2);
    if (dot(n, v) < 0.0) {
        n = -n;
    }

    let albedo = srgb_to_linear(base);
    if (!is_mat) {
        // Colormapped scalar field: neutral achromatic linear shading + sRGB OETF (no AgX desaturation).
        let ndotl_k = max(dot(n, l_key), 0.0);
        let ndotl_f = max(dot(n, l_fill), 0.0);
        let hemi = 0.34 + 0.14 * (0.5 * dot(n, up_s) + 0.5);
        let diff = hemi + 0.58 * ndotl_k + 0.14 * ndotl_f;
        let hv = v + l_key;
        let h = hv * inverseSqrt(max(dot(hv, hv), 1.0e-12));
        let spec = 0.045 * pow(max(dot(n, h), 0.0), 32.0) * ndotl_k;
        return vec4<f32>(srgb_oetf(albedo * diff + vec3<f32>(spec)), 1.0);
    }

    // Standard material surface: satin dielectric linear studio PBR + hemisphere/softbox IBL + AgX roll-off.
    let r = 0.48;
    let a = r * r;
    let a2 = a * a;
    let ndotv = max(dot(n, v), 1.0e-4);
    let f0 = vec3<f32>(0.04);

    var lin = eval_ggx_light(n, v, l_key, ndotv, albedo, f0, a2, vec3<f32>(2.15, 2.06, 1.94));
    lin += eval_ggx_light(n, v, l_fill, ndotv, albedo, f0, a2, vec3<f32>(0.58, 0.65, 0.78));
    lin += eval_ggx_light(n, v, l_rim, ndotv, albedo, f0, a2, vec3<f32>(0.75, 0.80, 0.90));

    let hemi_t = 0.5 * dot(n, up_s) + 0.5;
    let om_v = 1.0 - ndotv;
    let om_v2 = om_v * om_v;
    let f_env = f0 + (max(vec3<f32>(1.0 - r), f0) - f0) * (om_v2 * om_v2 * om_v);
    lin += (vec3<f32>(1.0) - f_env) * albedo * mix(vec3<f32>(0.18, 0.17, 0.16), vec3<f32>(0.42, 0.46, 0.54), hemi_t);

    let refl = reflect(-v, n);
    let env_t = smoothstep(-0.35 - 0.55 * r, 0.45 + 0.45 * r, dot(refl, up_s));
    var env_col = mix(vec3<f32>(0.14, 0.14, 0.15), vec3<f32>(0.62, 0.68, 0.78), env_t);
    let box1 = G.box1.xyz;
    let box2 = G.box2.xyz;
    let lobe1 = pow(max(dot(refl, box1), 0.0), mix(22.0, 2.2, r));
    let lobe2 = pow(max(dot(refl, box2), 0.0), mix(14.0, 2.0, r));
    env_col += vec3<f32>(0.90, 0.89, 0.86) * lobe1 * mix(1.0, 0.30, r);
    env_col += vec3<f32>(0.42, 0.48, 0.58) * lobe2 * mix(1.0, 0.32, r);
    lin += env_col * f_env * mix(1.0, 0.45, r * r);

    return vec4<f32>(agx_tonemap(lin, 1.15), 1.0);
}
