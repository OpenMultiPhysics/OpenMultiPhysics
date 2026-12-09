// CPU path: the vertices arrive already projected (clip space) with normal, normalized scalar and color, as the CPU
// projection of the 3D viewer delivers them. Only a pass-through vertex stage is needed. Appended to geom_draw.wgsl.

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) nrm: vec3<f32>,
    @location(1) t: f32,
    @location(2) col: vec4<f32>,
}

@vertex
fn vs_cpu(@location(0) clip: vec4<f32>, @location(1) ns: vec4<f32>, @location(2) col: vec4<f32>) -> VsOut {
    var o: VsOut;
    o.pos = clip;
    o.nrm = ns.xyz;
    o.t = ns.w;
    o.col = col;
    return o;
}
