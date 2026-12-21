// One iteration of the edge-avoiding a-trous wavelet filter (Dammertz et al. 2010) with intra-frame spatial
// variance-guided color stopping (Rousselle, Manzi & Zwicker 2013): 5 x 5 B3 kernel with step 2^iteration on the
// shading S, with edge-stopping weights from:
//   position: distance of the neighbor to the tangent plane of the pixel, in pixel footprints,
//   normal:   |n_p - n_q|^2,
//   color:    relative difference of S, with bandwidth modulated by intra-frame 3x3 detrended variance (propagated
//             across iterations as sum(w^2 var) / (sum w)^2) and 1 / sqrt(spp_eff),
// plus the field value of the colormap (sigma 2/256, so the shading does not bleed across steep field gradients) and the id of
// the surface.

@group(0) @binding(1) var<storage, read> gb: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> inp: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> outp: array<vec4<f32>>;

const SIGMA_Z: f32 = 3.0;
const SIGMA_N: f32 = 0.0625;
const SIGMA_U: f32 = 0.0078125;
const KERN: array<f32, 5> = array<f32, 5>(0.0625, 0.25, 0.375, 0.25, 0.0625);

@compute @workgroup_size(8, 8, 1)
fn dn_atrous(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = pa.dims.x;
    let h = pa.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let i = gid.y * w + gid.x;
    let g1 = gb[4u * i + 1u];
    if (g1.w < 0.0) {
        outp[i] = vec4<f32>(0.0);
        return;
    }
    let g0 = gb[4u * i];
    let g2_w = gb[4u * i + 2u].w;
    let pos = g0.xyz;
    let nrm = g1.xyz;
    let id = g1.w;
    let c = inp[i];
    let iter = pa.prm.x;
    let step = i32(1u << iter);
    let z = depth_of(pa.cur, pos);
    let fp = footprint(pa.cur, z);

    // Intra-frame 3x3 detrended spatial RGB variance at iteration 0 (Rousselle et al. 2013), in the same Euclidean RGB norm
    // as `dc` so chromatic noise on dark or saturated surfaces is captured cleanly. Modulated by Nehab effective sample count
    // spp_eff = spp * history_length (inp.w at iter 0). No temporal variance recursion.
    var v_c = c.w;
    if (iter == 0u) {
        let spp_eff = f32(max(pa.dims.z, 1u)) * max(c.w, 1.0);
        var nb_s = array<vec3<f32>, 9>(
            vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0),
            vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0),
            vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0),
        );
        var nb_ok = array<bool, 9>(false, false, false, false, false, false, false, false, false);
        var sum_s0 = vec3<f32>(0.0);
        var cnt_s = 0.0;
        let tol0 = SIGMA_Z * fp;
        for (var dy = -1; dy <= 1; dy++) {
            for (var dx = -1; dx <= 1; dx++) {
                let xi = i32(gid.x) + dx;
                let yi = i32(gid.y) + dy;
                let k3 = u32((dy + 1) * 3 + (dx + 1));
                if (xi < 0 || yi < 0 || xi >= i32(w) || yi >= i32(h)) {
                    continue;
                }
                let j = u32(yi) * w + u32(xi);
                let q1 = gb[4u * j + 1u];
                if (q1.w != id || dot(nrm, q1.xyz) < 0.9) {
                    continue;
                }
                let q0 = gb[4u * j];
                if (abs(dot(nrm, q0.xyz - pos)) > tol0 || abs(g0.w - q0.w) > 4.0 * SIGMA_U) {
                    continue;
                }
                let sq = max(inp[j].xyz, vec3<f32>(0.0));
                nb_s[k3] = sq;
                nb_ok[k3] = true;
                sum_s0 += sq;
                cnt_s += 1.0;
            }
        }
        let mean_s = sum_s0 / max(cnt_s, 1.0);
        let gx = select(vec3<f32>(0.0), 0.5 * (nb_s[5] - nb_s[3]), nb_ok[5] && nb_ok[3]);
        let gy = select(vec3<f32>(0.0), 0.5 * (nb_s[7] - nb_s[1]), nb_ok[7] && nb_ok[1]);
        var sum_v = 0.0;
        for (var dy = -1; dy <= 1; dy++) {
            for (var dx = -1; dx <= 1; dx++) {
                let k3 = u32((dy + 1) * 3 + (dx + 1));
                if (!nb_ok[k3]) {
                    continue;
                }
                let res = nb_s[k3] - (mean_s + gx * f32(dx) + gy * f32(dy));
                sum_v += dot(res, res);
            }
        }
        let v_sp = sum_v / max(cnt_s - 1.0, 1.0);
        let s_scale = length(max(c.xyz, vec3<f32>(0.0))) + 0.05;
        let damp = 1.0 / max(sqrt(spp_eff * 0.25), 1.0);
        v_c = (v_sp + (0.04 / spp_eff) * s_scale * s_scale) * damp;
    }

    let std_rel = sqrt(max(v_c, 0.0)) / (length(max(c.xyz, vec3<f32>(0.0))) + 0.05);
    let spp_floor = 0.25 / (sqrt(f32(max(pa.dims.z, 1u))) * f32(1u << iter));
    let max_sc = select(2.5, 0.22, g2_w < -0.5);
    let sigma_c = clamp(2.5 * std_rel + spp_floor, 0.03, max_sc);

    var sum_s = vec3<f32>(0.0);
    var sum_w = 0.0;
    var sum_w2v = 0.0;
    for (var dy = -2; dy <= 2; dy++) {
        for (var dx = -2; dx <= 2; dx++) {
            let xi = i32(gid.x) + dx * step;
            let yi = i32(gid.y) + dy * step;
            if (xi < 0 || yi < 0 || xi >= i32(w) || yi >= i32(h)) {
                continue;
            }
            let j = u32(yi) * w + u32(xi);
            let q1 = gb[4u * j + 1u];
            if (q1.w != id) {
                continue;
            }
            let kk = KERN[dx + 2] * KERN[dy + 2];
            let q = inp[j];
            var wgt = kk;
            if (dx != 0 || dy != 0) {
                let q0 = gb[4u * j];
                let d_plane = abs(dot(nrm, q0.xyz - pos));
                let d_px = length(vec2<f32>(f32(dx * step), f32(dy * step)));
                let tol = SIGMA_Z * fp * (0.5 + 0.1 * d_px);
                let wz = exp(-(d_plane * d_plane) / max(tol * tol, 1.0e-24));
                let dn = nrm - q1.xyz;
                let wn = exp(-dot(dn, dn) / SIGMA_N);
                let dc = length(c.xyz - q.xyz) / (0.5 * (length(c.xyz) + length(q.xyz)) + 0.05);
                let wc = exp(-(dc * dc) / max(sigma_c * sigma_c, 1.0e-6));
                let wu = exp(-abs(g0.w - q0.w) / SIGMA_U);
                wgt = kk * wz * wn * wc * wu;
            }
            let vq = select(q.w, v_c, iter == 0u);
            sum_s += wgt * q.xyz;
            sum_w += wgt;
            sum_w2v += wgt * wgt * vq;
        }
    }
    let w_inv = 1.0 / max(sum_w, 1.0e-12);
    outp[i] = vec4<f32>(sum_s * w_inv, sum_w2v * (w_inv * w_inv));
}
