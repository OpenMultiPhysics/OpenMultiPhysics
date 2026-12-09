// One iteration of the edge-avoiding a-trous wavelet filter (Dammertz et al. 2010): 5 x 5 B3 kernel with the holes of step
// 2^iteration on the shading S, with fixed edge-stopping weights, all of them products of Gaussians of the difference to the
// center pixel:
//   position: distance of the neighbor to the tangent plane of the pixel, in pixel footprints,
//   normal:   |n_p - n_q|^2,
//   color:    relative difference of S, with a width that halves at every iteration (sigma_c = COLOR_PHI / 2^iteration),
// plus the field value of the colormap (sigma 2/256, so the shading does not bleed across steep field gradients) and the id of
// the surface.

@group(0) @binding(1) var<storage, read> gb: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> inp: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> outp: array<vec4<f32>>;

const SIGMA_Z: f32 = 3.0;
const SIGMA_N: f32 = 0.0625;
const COLOR_PHI: f32 = 1.0;
const SIGMA_U: f32 = 0.0078125;

@compute @workgroup_size(8, 8, 1)
fn dn_atrous(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = pa.dims.x;
    let h = pa.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let i = gid.y * w + gid.x;
    let g1 = gb[3u * i + 1u];
    if (g1.w < 0.0) {
        outp[i] = vec4<f32>(0.0);
        return;
    }
    let g0 = gb[3u * i];
    let pos = g0.xyz;
    let nrm = g1.xyz;
    let id = g1.w;
    let c = inp[i];
    let step = i32(1u << pa.prm.x);
    let sigma_c = COLOR_PHI / f32(1u << pa.prm.x);
    let z = depth_of(pa.cur, pos);
    let fp = footprint(pa.cur, z);
    var kern = array<f32, 5>(0.0625, 0.25, 0.375, 0.25, 0.0625);
    var sum_s = vec3<f32>(0.0);
    var sum_w = 0.0;
    for (var dy = -2; dy <= 2; dy++) {
        for (var dx = -2; dx <= 2; dx++) {
            let xi = i32(gid.x) + dx * step;
            let yi = i32(gid.y) + dy * step;
            if (xi < 0 || yi < 0 || xi >= i32(w) || yi >= i32(h)) {
                continue;
            }
            let j = u32(yi) * w + u32(xi);
            let q1 = gb[3u * j + 1u];
            if (q1.w != id) {
                continue;
            }
            let kk = kern[dx + 2] * kern[dy + 2];
            let q = inp[j];
            var wgt = kk;
            if (dx != 0 || dy != 0) {
                let q0 = gb[3u * j];
                let d_plane = abs(dot(nrm, q0.xyz - pos));
                let d_px = length(vec2<f32>(f32(dx * step), f32(dy * step)));
                let tol = SIGMA_Z * fp * (0.5 + 0.1 * d_px);
                let wz = exp(-(d_plane * d_plane) / max(tol * tol, 1.0e-24));
                let dn = nrm - q1.xyz;
                let wn = exp(-dot(dn, dn) / SIGMA_N);
                let dc = length(c.xyz - q.xyz) / (0.5 * (length(c.xyz) + length(q.xyz)) + 0.05);
                let wc = exp(-(dc * dc) / (sigma_c * sigma_c));
                let wu = exp(-abs(g0.w - q0.w) / SIGMA_U);
                wgt = kk * wz * wn * wc * wu;
            }
            sum_s += wgt * q.xyz;
            sum_w += wgt;
        }
    }
    outp[i] = vec4<f32>(sum_s / max(sum_w, 1.0e-12), 0.0);
}
