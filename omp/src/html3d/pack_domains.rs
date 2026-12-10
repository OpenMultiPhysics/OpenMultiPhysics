//! Domain-specific `OMP3D v1` packers: CFD (2D/3D LBM planes, volumes,
//! subdomains, Lagrangian particles), Magnetics (3D tetrahedral, 2D planar /
//! axisymmetric, 3D-anchored magnetic actuators), Rocket Nozzle finite-volume
//! fields, and WBM / harmonic complex 3D fields.

use super::pack::{
    BoundsAcc, add3, cross3, dot3, norm3, sanitize_f32, sanitize_f64, scale3, select_frame_indices,
    sub3,
};
use super::{BinPacker, Html3dOptions};
use crate::cfd::viz::{QField, VolFrame};
use crate::mag::viz::{MagCoil3dViz, MagRegionKind};
use crate::run::CaseResult;
use serde_json::{Value as JsonValue, json};
use std::collections::HashMap;
use std::f64::consts::TAU;

// --------------------------------------------------------------------------- orthonormal basis

fn norm_or(a: [f64; 3], fallback: [f64; 3]) -> [f64; 3] {
    let l = dot3(a, a).sqrt();
    if l > 1e-12 && l.is_finite() {
        scale3(a, 1.0 / l)
    } else {
        fallback
    }
}

/// Right-handed orthonormal basis `(u, v, w)` with `w` aligned to `axis`
/// (exact identity `([1,0,0], [0,1,0], [0,0,1])` for `+Z`; matches `app::mag3d::ortho_basis`).
pub(crate) fn ortho_basis(axis: [f64; 3]) -> ([f64; 3], [f64; 3], [f64; 3]) {
    let w = norm_or(axis, [0.0, 0.0, 1.0]);
    if w[0].abs() < 0.9 {
        let v = norm_or(cross3(w, [1.0, 0.0, 0.0]), [0.0, 1.0, 0.0]);
        let u = cross3(v, w);
        (u, v, w)
    } else {
        let u = norm_or(cross3([0.0, 1.0, 0.0], w), [0.0, 0.0, -1.0]);
        let v = cross3(w, u);
        (u, v, w)
    }
}

// --------------------------------------------------------------------------- 1. CFD domains

fn downsample_qfield(qf: &QField, src: [usize; 3], dst: [usize; 3]) -> Vec<f32> {
    if qf.is_empty() || src[0] * src[1] * src[2] != qf.len() {
        return Vec::new();
    }
    let decoded = qf.decode();
    let (snx, sny, snz) = (src[0], src[1], src[2]);
    let (dnx, dny, dnz) = (dst[0], dst[1], dst[2]);
    let mut out = vec![0.0f32; dnx * dny * dnz];
    for dk in 0..dnz {
        let k0 = (dk * snz) / dnz;
        let k1 = (((dk + 1) * snz) / dnz).max(k0 + 1).min(snz);
        for dj in 0..dny {
            let j0 = (dj * sny) / dny;
            let j1 = (((dj + 1) * sny) / dny).max(j0 + 1).min(sny);
            for di in 0..dnx {
                let i0 = (di * snx) / dnx;
                let i1 = (((di + 1) * snx) / dnx).max(i0 + 1).min(snx);
                let mut sum = 0.0f64;
                let mut cnt = 0usize;
                for k in k0..k1 {
                    for j in j0..j1 {
                        let row = (k * sny + j) * snx;
                        for i in i0..i1 {
                            let v = decoded[row + i];
                            if v.is_finite() {
                                sum += v as f64;
                                cnt += 1;
                            }
                        }
                    }
                }
                out[(dk * dny + dj) * dnx + di] = if cnt > 0 { (sum / cnt as f64) as f32 } else { 0.0 };
            }
        }
    }
    out
}

fn downsample_u8(data: &[u8], src: [usize; 3], dst: [usize; 3]) -> Vec<u8> {
    if data.len() != src[0] * src[1] * src[2] {
        return vec![0; dst[0] * dst[1] * dst[2]];
    }
    let (snx, sny, snz) = (src[0], src[1], src[2]);
    let (dnx, dny, dnz) = (dst[0], dst[1], dst[2]);
    let mut out = vec![0u8; dnx * dny * dnz];
    for dk in 0..dnz {
        let k0 = (dk * snz) / dnz;
        let k1 = (((dk + 1) * snz) / dnz).max(k0 + 1).min(snz);
        for dj in 0..dny {
            let j0 = (dj * sny) / dny;
            let j1 = (((dj + 1) * sny) / dny).max(j0 + 1).min(sny);
            for di in 0..dnx {
                let i0 = (di * snx) / dnx;
                let i1 = (((di + 1) * snx) / dnx).max(i0 + 1).min(snx);
                let mut sum = 0u64;
                let mut cnt = 0u64;
                for k in k0..k1 {
                    for j in j0..j1 {
                        let row = (k * sny + j) * snx;
                        for i in i0..i1 {
                            sum += data[row + i] as u64;
                            cnt += 1;
                        }
                    }
                }
                out[(dk * dny + dj) * dnx + di] = if cnt > 0 {
                    ((sum + cnt / 2) / cnt).min(255) as u8
                } else {
                    0
                };
            }
        }
    }
    out
}

fn pack_vol_frame(v: &VolFrame, max_dim: usize, bin: &mut BinPacker) -> JsonValue {
    let cap = max_dim.max(8);
    let max_n = v.n[0].max(v.n[1]).max(v.n[2]);
    if max_n <= cap {
        let mut obj = json!({
            "n": v.n,
            "nx": v.n[0],
            "ny": v.n[1],
            "nz": v.n[2],
            "ux": bin.push_qfield(&v.ux),
            "uy": bin.push_qfield(&v.uy),
            "uz": bin.push_qfield(&v.uz),
            "p": bin.push_qfield(&v.p),
            "solid": bin.push_u8(&v.solid),
        });
        let m = obj.as_object_mut().unwrap();
        if !v.temp.is_empty() {
            m.insert("temp".into(), bin.push_qfield(&v.temp));
        }
        if !v.extra.is_empty() {
            let ex: Vec<JsonValue> = v.extra.iter().map(|q| bin.push_qfield(q)).collect();
            m.insert("extras".into(), JsonValue::Array(ex));
        }
        return obj;
    }

    let scale = cap as f64 / max_n as f64;
    let dst = [
        ((v.n[0] as f64 * scale).round() as usize).clamp(1, cap),
        ((v.n[1] as f64 * scale).round() as usize).clamp(1, cap),
        ((v.n[2] as f64 * scale).round() as usize).clamp(1, cap),
    ];
    let ux = downsample_qfield(&v.ux, v.n, dst);
    let uy = downsample_qfield(&v.uy, v.n, dst);
    let uz = downsample_qfield(&v.uz, v.n, dst);
    let p = downsample_qfield(&v.p, v.n, dst);
    let solid = downsample_u8(&v.solid, v.n, dst);

    let mut obj = json!({
        "n": dst,
        "nx": dst[0],
        "ny": dst[1],
        "nz": dst[2],
        "ux": bin.push_u16q(&ux),
        "uy": bin.push_u16q(&uy),
        "uz": bin.push_u16q(&uz),
        "p": bin.push_u16q(&p),
        "solid": bin.push_u8(&solid),
    });
    let m = obj.as_object_mut().unwrap();
    if !v.temp.is_empty() {
        let temp = downsample_qfield(&v.temp, v.n, dst);
        m.insert("temp".into(), bin.push_u16q(&temp));
    }
    if !v.extra.is_empty() {
        let ex: Vec<JsonValue> = v
            .extra
            .iter()
            .map(|q| {
                let d = downsample_qfield(q, v.n, dst);
                bin.push_u16q(&d)
            })
            .collect();
        m.insert("extras".into(), JsonValue::Array(ex));
    }
    obj
}

pub(crate) fn pack_cfd(
    res: &CaseResult,
    opts: &Html3dOptions,
    bin: &mut BinPacker,
    bounds: &mut BoundsAcc,
) -> Vec<JsonValue> {
    let Some(cfd) = &res.cfd else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for d in &cfd.domains {
        if d.frames.is_empty() {
            continue;
        }
        let fids = select_frame_indices(d.frames.len(), opts.animate, opts.max_cfd_frames);
        let size = if d.size[0] > 0.0 && d.size[1] > 0.0 && d.size[2] > 0.0 {
            d.size
        } else {
            let mut s = [0.0; 3];
            s[d.axes[0]] = d.extent[0].max(1e-6);
            s[d.axes[1]] = d.extent[1].max(1e-6);
            s[d.axes[2]] = d.dx.max(1e-6);
            s
        };
        let lo0 = d.frames[fids[0]].lo(d.axes);

        let subdomains: Vec<JsonValue> = d
            .subdomains
            .iter()
            .map(|sd| {
                let lo = sd.lo.map(sanitize_f64);
                let hi = sd.hi.map(sanitize_f64);
                json!({
                    "sid": sd.sid,
                    "deviceId": sd.device_id,
                    "runtime": sd.runtime,
                    "lo": lo,
                    "hi": hi,
                    "size": [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]],
                })
            })
            .collect();

        let extras: Vec<JsonValue> = d
            .extras
            .iter()
            .map(|e| {
                json!({
                    "name": e.name,
                    "unit": e.unit,
                    "group": e.group,
                    "signed": e.signed,
                })
            })
            .collect();

        let part_sets: Vec<JsonValue> = d
            .part_sets
            .iter()
            .map(|ps| {
                json!({
                    "comp": ps.comp,
                    "id": ps.id,
                    "coupled": ps.coupled,
                    "diameter": sanitize_f64(ps.diameter),
                    "density": sanitize_f64(ps.density),
                })
            })
            .collect();

        let mut frames_json = Vec::with_capacity(fids.len());
        for &fi in &fids {
            let fr = &d.frames[fi];
            let lo = fr.lo(d.axes);
            bounds.expand(lo);
            bounds.expand(add3(lo, size));

            let mut plane_obj = json!({
                "w": fr.w,
                "h": fr.h,
                "nx": fr.w,
                "ny": fr.h,
                "origin": fr.origin.map(sanitize_f64),
                "ua": bin.push_u16q(&fr.ua),
                "ub": bin.push_u16q(&fr.ub),
                "p": bin.push_u16q(&fr.p),
                "solid": bin.push_u8(&fr.solid),
            });
            let pm = plane_obj.as_object_mut().unwrap();
            if !fr.un.is_empty() {
                pm.insert("un".into(), bin.push_u16q(&fr.un));
            }
            if !fr.temp.is_empty() {
                pm.insert("temp".into(), bin.push_u16q(&fr.temp));
            }
            if !fr.extra.is_empty() {
                let ex: Vec<JsonValue> = fr.extra.iter().map(|ep| bin.push_u16q(&ep.v)).collect();
                pm.insert("extras".into(), JsonValue::Array(ex));
            }

            let vol_json = fr
                .vol
                .as_deref()
                .filter(|v| v.n[0] > 0 && v.n[1] > 0 && v.n[2] > 0)
                .map(|v| pack_vol_frame(v, opts.max_vol_dim, bin));

            let parts_json: Vec<JsonValue> = fr
                .particles
                .iter()
                .map(|pf| {
                    let pos: Vec<f32> = pf.pos.iter().flat_map(|p| p.map(sanitize_f32)).collect();
                    let vel: Vec<f32> = pf.vel.iter().flat_map(|v| v.map(sanitize_f32)).collect();
                    json!({
                        "setId": pf.set_id,
                        "pos": bin.push_f32(&pos),
                        "vel": bin.push_f32(&vel),
                    })
                })
                .collect();

            let mut fobj = json!({
                "t": sanitize_f64(fr.t),
                "lo": lo.map(sanitize_f64),
                "plane": plane_obj,
                "particles": parts_json,
            });
            if let Some(vj) = vol_json {
                fobj.as_object_mut().unwrap().insert("vol".into(), vj);
            }
            frames_json.push(fobj);
        }

        out.push(json!({
            "comp": d.comp,
            "compId": d.comp,
            "name": d.comp,
            "dim3": d.dim3,
            "thermal": d.thermal,
            "freeSurface": d.free_surface,
            "axes": d.axes,
            "extent": d.extent.map(sanitize_f64),
            "size": size.map(sanitize_f64),
            "lo": lo0.map(sanitize_f64),
            "planeAxis": d.axes[2],
            "planeAt": sanitize_f64(d.plane_at),
            "planeDesc": d.plane,
            "uRef": sanitize_f64(d.u_ref),
            "subdomains": subdomains,
            "extras": extras,
            "partSets": part_sets,
            "frames": frames_json,
        }));
    }
    out
}

// --------------------------------------------------------------------------- 2. 3D Magnetics

fn is_air_name(name: &str) -> bool {
    let ln = name.to_ascii_lowercase();
    ln.contains("air") || ln.contains("vacuum")
}

/// Generates 3D coil line segments (helix / rect / circular loop + current chevrons + outer cage)
/// matching `app::mag3d::emit_3d_coil`.
fn build_coil_lines(coil: &MagCoil3dViz, bounds: &mut BoundsAcc) -> Vec<f32> {
    let mut segs: Vec<f32> = Vec::new();
    let push_seg = |a: [f64; 3], b: [f64; 3], bnds: &mut BoundsAcc, segs: &mut Vec<f32>| {
        bnds.expand(a);
        bnds.expand(b);
        segs.extend_from_slice(&[
            sanitize_f32(a[0] as f32),
            sanitize_f32(a[1] as f32),
            sanitize_f32(a[2] as f32),
            sanitize_f32(b[0] as f32),
            sanitize_f32(b[1] as f32),
            sanitize_f32(b[2] as f32),
        ]);
    };
    let push_chevron = |pos: [f64; 3],
                        tan: [f64; 3],
                        side: [f64; 3],
                        size: f64,
                        segs: &mut Vec<f32>| {
        let tip = add3(pos, scale3(tan, 0.5 * size));
        let back = sub3(pos, scale3(tan, 0.5 * size));
        let w1 = add3(back, scale3(side, 0.42 * size));
        let w2 = sub3(back, scale3(side, 0.42 * size));
        for w in [w1, w2] {
            segs.extend_from_slice(&[
                tip[0] as f32,
                tip[1] as f32,
                tip[2] as f32,
                w[0] as f32,
                w[1] as f32,
                w[2] as f32,
            ]);
        }
    };

    let (u, v, w) = ortho_basis(coil.axis);
    let c = coil.center;
    let r = coil.radius.abs().max(1e-5);
    let shape = coil.shape.trim().to_ascii_lowercase();

    let pt_cyl = |rad: f64, th: f64, z: f64| -> [f64; 3] {
        let (sn, cs) = th.sin_cos();
        let rc = rad * cs;
        let rs = rad * sn;
        [
            c[0] + rc * u[0] + rs * v[0] + z * w[0],
            c[1] + rc * u[1] + rs * v[1] + z * w[1],
            c[2] + rc * u[2] + rs * v[2] + z * w[2],
        ]
    };

    if shape.contains("solenoid") || shape.contains("helix") {
        let r_out = if coil.r_outer > r { coil.r_outer } else { r };
        let r_mid = 0.5 * (r + r_out);
        let len = coil.length.abs().max(0.15 * r);
        let n_turns = (coil.turns.abs().round() as usize).clamp(5, 14);
        let total = n_turns * 24;
        let mut prev = pt_cyl(r_mid, 0.0, -0.5 * len);
        for i in 1..=total {
            let s = i as f64 / total as f64;
            let cur = pt_cyl(r_mid, TAU * n_turns as f64 * s, (s - 0.5) * len);
            push_seg(prev, cur, bounds, &mut segs);
            prev = cur;
        }
        let ah = (0.14 * r_mid).clamp(1e-4, 0.06);
        for k in 0..4 {
            let s = (k as f64 + 0.5) / 4.0;
            let th = TAU * n_turns as f64 * s;
            let z = (s - 0.5) * len;
            let (sn, cs) = th.sin_cos();
            let pos = pt_cyl(r_mid, th, z);
            let tan = norm_or(add3(scale3(u, -sn), scale3(v, cs)), v);
            let rad_dir = norm_or(add3(scale3(u, cs), scale3(v, sn)), u);
            push_chevron(pos, tan, rad_dir, ah, &mut segs);
        }
        if r_out > r * 1.04 {
            for &z in &[-0.5 * len, 0.5 * len] {
                let mut pr = pt_cyl(r_out, 0.0, z);
                for k in 1..=36 {
                    let cur = pt_cyl(r_out, TAU * k as f64 / 36.0, z);
                    push_seg(pr, cur, bounds, &mut segs);
                    pr = cur;
                }
            }
            for k in 0..4 {
                let th = TAU * k as f64 / 4.0;
                push_seg(pt_cyl(r_out, th, -0.5 * len), pt_cyl(r_out, th, 0.5 * len), bounds, &mut segs);
            }
        }
    } else if shape.contains("rect") {
        let hw = r;
        let hh = if coil.r_outer > 1e-5 { coil.r_outer } else { r };
        let z_vals: &[f64] = if coil.length.abs() > 1e-5 {
            &[-0.5 * coil.length.abs(), 0.5 * coil.length.abs()]
        } else {
            &[0.0]
        };
        let corners_2d = [[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]];
        let map_rect = |x: f64, y: f64, z: f64| -> [f64; 3] {
            [
                c[0] + x * u[0] + y * v[0] + z * w[0],
                c[1] + x * u[1] + y * v[1] + z * w[1],
                c[2] + x * u[2] + y * v[2] + z * w[2],
            ]
        };
        let ah = (0.14 * hw.min(hh)).clamp(1e-4, 0.06);
        for &z in z_vals {
            let pts: Vec<[f64; 3]> = corners_2d.iter().map(|&[x, y]| map_rect(x, y, z)).collect();
            for s in 0..4 {
                let a = pts[s];
                let b = pts[(s + 1) % 4];
                push_seg(a, b, bounds, &mut segs);
                let mid = scale3(add3(a, b), 0.5);
                let tan = norm_or(sub3(b, a), u);
                let side = norm_or(cross3(tan, w), v);
                push_chevron(mid, tan, side, ah, &mut segs);
            }
        }
        if z_vals.len() == 2 {
            for &[x, y] in &corners_2d {
                push_seg(map_rect(x, y, z_vals[0]), map_rect(x, y, z_vals[1]), bounds, &mut segs);
            }
        }
    } else {
        const N_RING: usize = 48;
        let mut prev = pt_cyl(r, 0.0, 0.0);
        for k in 1..=N_RING {
            let cur = pt_cyl(r, TAU * k as f64 / N_RING as f64, 0.0);
            push_seg(prev, cur, bounds, &mut segs);
            prev = cur;
        }
        let ah = (0.14 * r).clamp(1e-4, 0.06);
        for k in 0..4 {
            let th = TAU * k as f64 / 4.0;
            let (sn, cs) = th.sin_cos();
            let pos = pt_cyl(r, th, 0.0);
            let tan = norm_or(add3(scale3(u, -sn), scale3(v, cs)), v);
            let rad_dir = norm_or(add3(scale3(u, cs), scale3(v, sn)), u);
            push_chevron(pos, tan, rad_dir, ah, &mut segs);
        }
    }
    segs
}

fn sorted_face(a: u32, b: u32, c: u32) -> [u32; 3] {
    let mut f = [a, b, c];
    f.sort_unstable();
    f
}

pub(crate) fn pack_mag3d(
    res: &CaseResult,
    opts: &Html3dOptions,
    bin: &mut BinPacker,
    bounds: &mut BoundsAcc,
) -> Vec<JsonValue> {
    let Some(m3d) = &res.mag_3d else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for dom in &m3d.domains {
        if dom.frames.is_empty() || dom.verts.is_empty() {
            continue;
        }
        for p in &dom.verts {
            bounds.expand([p[0] as f64, p[1] as f64, p[2] as f64]);
        }

        let air_region: Option<usize> = dom.region_names.iter().position(|n| is_air_name(n));
        let is_tet_air = |ti: usize| -> bool {
            let rid = dom.elem_region.get(ti).copied().unwrap_or(0) as usize;
            dom.region_names.get(rid).is_some_and(|n| is_air_name(n))
        };

        // Map each triangular tet face -> owning tet index (preferring non-air tet on interfaces).
        let mut face_to_tet: HashMap<[u32; 3], u32> = HashMap::with_capacity(dom.tets.len() * 2);
        for (ti, t) in dom.tets.iter().enumerate() {
            let ti_u32 = ti as u32;
            let air = is_tet_air(ti);
            let faces = [
                sorted_face(t[0], t[1], t[2]),
                sorted_face(t[0], t[1], t[3]),
                sorted_face(t[0], t[2], t[3]),
                sorted_face(t[1], t[2], t[3]),
            ];
            for fk in faces {
                face_to_tet
                    .entry(fk)
                    .and_modify(|cur| {
                        if !air && is_tet_air(*cur as usize) {
                            *cur = ti_u32;
                        }
                    })
                    .or_insert(ti_u32);
            }
        }

        let mut surf_tet: Vec<u32> = Vec::with_capacity(dom.surf_tris.len());
        let mut surf_is_air: Vec<u8> = Vec::with_capacity(dom.surf_tris.len());
        for st in &dom.surf_tris {
            let fk = sorted_face(st[0], st[1], st[2]);
            if let Some(&ti) = face_to_tet.get(&fk) {
                surf_tet.push(ti);
                surf_is_air.push(u8::from(is_tet_air(ti as usize)));
            } else {
                surf_tet.push(0);
                surf_is_air.push(0);
            }
        }

        let flat_verts: Vec<f32> = dom
            .verts
            .iter()
            .flat_map(|p| p.map(sanitize_f32))
            .collect();
        let flat_tets: Vec<u32> = dom.tets.iter().flat_map(|t| *t).collect();
        let flat_surf: Vec<u32> = dom.surf_tris.iter().flat_map(|t| *t).collect();

        let coils: Vec<JsonValue> = dom
            .coils
            .iter()
            .map(|c| {
                let segs = build_coil_lines(c, bounds);
                json!({
                    "name": c.name,
                    "shape": c.shape,
                    "center": c.center.map(sanitize_f64),
                    "axis": c.axis.map(sanitize_f64),
                    "radius": sanitize_f64(c.radius),
                    "rOuter": sanitize_f64(c.r_outer),
                    "length": sanitize_f64(c.length),
                    "turns": sanitize_f64(c.turns),
                    "lines": bin.push_f32(&segs),
                })
            })
            .collect();

        let probes: Vec<JsonValue> = dom
            .probes
            .iter()
            .map(|p| {
                bounds.expand(p.pos);
                json!({
                    "name": p.name,
                    "pos": p.pos.map(sanitize_f64),
                })
            })
            .collect();

        let fids = select_frame_indices(dom.frames.len(), opts.animate, opts.max_frames);
        let mut frames_json = Vec::with_capacity(fids.len());
        for &fi in &fids {
            let fr = &dom.frames[fi];
            let mut fobj = json!({
                "t": sanitize_f64(fr.t),
                "freq": fr.freq.map(sanitize_f64),
            });
            let m = fobj.as_object_mut().unwrap();
            let mut put_q = |key: &str, qf: &QField| {
                if !qf.is_empty() {
                    m.insert(key.into(), bin.push_qfield(qf));
                }
            };
            // ALL 12 fields of Mag3dField + harmonic imaginary parts
            put_q("bMag", &fr.b_mag);
            put_q("bx", &fr.bx);
            put_q("by", &fr.by);
            put_q("bz", &fr.bz);
            put_q("hMag", &fr.h_mag);
            put_q("hx", &fr.hx);
            put_q("hy", &fr.hy);
            put_q("hz", &fr.hz);
            put_q("jMag", &fr.j_mag);
            put_q("loss", &fr.loss_density);
            put_q("energy", &fr.energy_density);
            put_q("phi", &fr.phi);
            put_q("bxIm", &fr.bx_im);
            put_q("byIm", &fr.by_im);
            put_q("bzIm", &fr.bz_im);
            frames_json.push(fobj);
        }

        out.push(json!({
            "comp": dom.comp,
            "compId": dom.comp,
            "name": dom.comp,
            "verts": bin.push_f32(&flat_verts),
            "tets": bin.push_u32(&flat_tets),
            "surfTris": bin.push_u32(&flat_surf),
            "surfTet": bin.push_u32(&surf_tet),
            "surfIsAir": bin.push_u8(&surf_is_air),
            "elemRegion": bin.push_u32(&dom.elem_region),
            "regionNames": dom.region_names,
            "airRegion": air_region,
            "coils": coils,
            "probes": probes,
            "frames": frames_json,
        }));
    }
    out
}

// --------------------------------------------------------------------------- 3. 2D / Axisymmetric Magnetics

fn region_kind_str(k: MagRegionKind) -> &'static str {
    match k {
        MagRegionKind::Air => "air",
        MagRegionKind::Core => "core",
        MagRegionKind::Magnet => "magnet",
        MagRegionKind::Winding => "winding",
        MagRegionKind::Conductor => "conductor",
    }
}

pub(crate) fn pack_mag2d(
    res: &CaseResult,
    opts: &Html3dOptions,
    bin: &mut BinPacker,
    bounds: &mut BoundsAcc,
) -> Vec<JsonValue> {
    let Some(mag) = &res.mag else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for d in &mag.domains {
        if d.frames.is_empty() || d.nodes.is_empty() || d.tris.is_empty() {
            continue;
        }
        let (u, v, w) = ortho_basis(d.axis);
        let origin = d.origin.map(sanitize_f64);
        let depth = sanitize_f64(d.depth).max(0.0);

        // Expand 3D bounds accurately for planar (extruded depth) or axisymmetric (revolved).
        let (mut dlo, mut dhi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        for p in &d.nodes {
            dlo[0] = dlo[0].min(p[0] as f64);
            dlo[1] = dlo[1].min(p[1] as f64);
            dhi[0] = dhi[0].max(p[0] as f64);
            dhi[1] = dhi[1].max(p[1] as f64);
        }
        if dlo[0].is_finite() {
            if d.axisymmetric {
                let r_max = dhi[0].abs().max(dlo[0].abs());
                for &sx in &[-r_max, r_max] {
                    for &sy in &[-r_max, r_max] {
                        for &sz in &[dlo[1], dhi[1]] {
                            bounds.expand([
                                origin[0] + sx * u[0] + sy * v[0] + sz * w[0],
                                origin[1] + sx * u[1] + sy * v[1] + sz * w[1],
                                origin[2] + sx * u[2] + sy * v[2] + sz * w[2],
                            ]);
                        }
                    }
                }
            } else {
                let hz = 0.5 * depth;
                for &sx in &[dlo[0], dhi[0]] {
                    for &sy in &[dlo[1], dhi[1]] {
                        for &sz in &[-hz, hz] {
                            bounds.expand([
                                origin[0] + sx * u[0] + sy * v[0] + sz * w[0],
                                origin[1] + sx * u[1] + sy * v[1] + sz * w[1],
                                origin[2] + sx * u[2] + sy * v[2] + sz * w[2],
                            ]);
                        }
                    }
                }
            }
        }

        let flat_nodes: Vec<f32> = d
            .nodes
            .iter()
            .flat_map(|p| [sanitize_f32(p[0]), sanitize_f32(p[1])])
            .collect();
        let flat_tris: Vec<u32> = d.tris.iter().flat_map(|t| *t).collect();
        let flat_edges: Vec<f32> = d
            .boundary_edges
            .iter()
            .flat_map(|e| {
                [
                    sanitize_f32(e[0][0]),
                    sanitize_f32(e[0][1]),
                    sanitize_f32(e[1][0]),
                    sanitize_f32(e[1][1]),
                ]
            })
            .collect();

        let region_is_air: Vec<bool> = d
            .region_kinds
            .iter()
            .map(|k| *k == MagRegionKind::Air)
            .collect();
        let region_kinds: Vec<&str> = d.region_kinds.iter().map(|k| region_kind_str(*k)).collect();

        let probes: Vec<JsonValue> = d
            .probes
            .iter()
            .map(|p| json!({ "name": p.name, "pos": p.pos.map(sanitize_f64) }))
            .collect();

        let fids = select_frame_indices(d.frames.len(), opts.animate, opts.max_frames);
        let mut frames_json = Vec::with_capacity(fids.len());
        for &fi in &fids {
            let fr = &d.frames[fi];
            let mut fobj = json!({
                "t": sanitize_f64(fr.t),
                "freq": fr.freq.map(sanitize_f64),
                "rotorAngle": sanitize_f64(fr.rotor_angle),
                "translation": sanitize_f64(fr.translation),
            });
            let m = fobj.as_object_mut().unwrap();

            // ALL 10 Mag2d fields
            let b_mag: Vec<f32> = if !fr.b_mag.is_empty() {
                fr.b_mag.clone()
            } else {
                fr.bx
                    .iter()
                    .zip(&fr.by)
                    .map(|(&x, &y)| x.hypot(y))
                    .collect()
            };
            if !b_mag.is_empty() {
                m.insert("bMag".into(), bin.push_u16q(&b_mag));
            }
            if !fr.bx.is_empty() {
                m.insert("bx".into(), bin.push_u16q(&fr.bx));
            }
            if !fr.by.is_empty() {
                m.insert("by".into(), bin.push_u16q(&fr.by));
            }
            if !fr.hx.is_empty() && !fr.hy.is_empty() {
                let h_mag: Vec<f32> = fr.hx.iter().zip(&fr.hy).map(|(&x, &y)| x.hypot(y)).collect();
                m.insert("hMag".into(), bin.push_u16q(&h_mag));
            }
            if !fr.hx.is_empty() {
                m.insert("hx".into(), bin.push_u16q(&fr.hx));
            }
            if !fr.hy.is_empty() {
                m.insert("hy".into(), bin.push_u16q(&fr.hy));
            }
            if !fr.potential.is_empty() {
                m.insert("az".into(), bin.push_u16q(&fr.potential));
            }
            if !fr.j_mag.is_empty() {
                m.insert("jMag".into(), bin.push_u16q(&fr.j_mag));
            }
            if !fr.loss_density.is_empty() {
                m.insert("loss".into(), bin.push_u16q(&fr.loss_density));
            }
            if !fr.energy_density.is_empty() {
                m.insert("energy".into(), bin.push_u16q(&fr.energy_density));
            }
            // Harmonic imaginary parts
            if !fr.potential_im.is_empty() {
                m.insert("azIm".into(), bin.push_u16q(&fr.potential_im));
            }
            if !fr.bx_im.is_empty() {
                m.insert("bxIm".into(), bin.push_u16q(&fr.bx_im));
            }
            if !fr.by_im.is_empty() {
                m.insert("byIm".into(), bin.push_u16q(&fr.by_im));
            }
            if !fr.hx_im.is_empty() {
                m.insert("hxIm".into(), bin.push_u16q(&fr.hx_im));
            }
            if !fr.hy_im.is_empty() {
                m.insert("hyIm".into(), bin.push_u16q(&fr.hy_im));
            }
            frames_json.push(fobj);
        }

        out.push(json!({
            "comp": d.comp,
            "compId": d.comp,
            "name": d.comp,
            "axisymmetric": d.axisymmetric,
            "depth": depth,
            "origin": origin,
            "axis": w,
            "uAxis": u,
            "vAxis": v,
            "motionAxis": d.motion_axis.map(sanitize_f64),
            "nodes": bin.push_f32(&flat_nodes),
            "tris": bin.push_u32(&flat_tris),
            "elemRegion": bin.push_u32(&d.elem_region),
            "regionNames": d.region_names,
            "regionKinds": region_kinds,
            "regionIsAir": region_is_air,
            "boundaryEdges": bin.push_f32(&flat_edges),
            "probes": probes,
            "frames": frames_json,
        }));
    }
    out
}

// --------------------------------------------------------------------------- 4. 3D-Anchored Magnetic Actuators

pub(crate) fn pack_mag_devices(
    res: &CaseResult,
    opts: &Html3dOptions,
    bounds: &mut BoundsAcc,
) -> Vec<JsonValue> {
    let Some(mag) = &res.mag else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for dev in &mag.devices {
        let Some(meta) = &dev.anchor_3d else {
            continue;
        };
        if dev.frames.is_empty() {
            continue;
        }
        let anchor = meta.origin.map(sanitize_f64);
        let axis = norm3(meta.axis.map(sanitize_f64));
        let radius = sanitize_f64(meta.radius).abs().max(4e-3);
        let length = sanitize_f64(meta.length).abs().max(2.0 * radius);
        bounds.expand_radius(anchor, radius.max(0.6 * length) * 2.0);

        let fids = select_frame_indices(dev.frames.len(), opts.animate, opts.max_frames);
        let frames: Vec<JsonValue> = fids
            .iter()
            .map(|&fi| {
                let fr = &dev.frames[fi];
                json!({
                    "t": sanitize_f64(fr.t),
                    "freq": fr.freq.map(sanitize_f64),
                    "disp": sanitize_f64(fr.position_m),
                    "b": sanitize_f64(fr.b_t),
                    "h": sanitize_f64(fr.h_am),
                    "flux": sanitize_f64(fr.flux_wb),
                    "current": sanitize_f64(fr.current_a),
                    "voltage": sanitize_f64(fr.voltage_v),
                    "inductance": sanitize_f64(fr.inductance_h),
                    "force": sanitize_f64(fr.force_n),
                    "torque": sanitize_f64(fr.torque_nm),
                    "energy": sanitize_f64(fr.energy_j),
                    "coreLoss": sanitize_f64(fr.core_loss_w),
                    "copperLoss": sanitize_f64(fr.copper_loss_w),
                    "gap": sanitize_f64(fr.gap_m),
                })
            })
            .collect();

        out.push(json!({
            "comp": dev.comp,
            "compId": dev.comp,
            "name": dev.comp,
            "kind": dev.kind,
            "anchor": anchor,
            "axis": axis,
            "radius": radius,
            "length": length,
            "g0": sanitize_f64(meta.g0),
            "gapSign": sanitize_f64(meta.gap_sign),
            "nTurns": sanitize_f64(meta.n_turns),
            "bodyComp": meta.body_comp,
            "frames": frames,
        }));
    }
    out
}

// --------------------------------------------------------------------------- 5. Rocket Nozzle FV Fields

pub(crate) fn pack_nozzles(
    res: &CaseResult,
    opts: &Html3dOptions,
    bin: &mut BinPacker,
    bounds: &mut BoundsAcc,
) -> Vec<JsonValue> {
    let mut out = Vec::new();
    for nf in &res.nozzle_fields {
        if nf.frames.is_empty()
            || nf.fields.is_empty()
            || nf.ni == 0
            || nf.nj == 0
            || nf.x.len() < 2
            || nf.r_wall.len() != nf.x.len()
        {
            continue;
        }
        let ax = norm3(nf.axis.map(|c| sanitize_f32(c) as f64));
        let tp = nf.throat_pos.map(|c| sanitize_f32(c) as f64);
        let x_lo = nf.x.first().copied().unwrap_or(0.0) as f64 - nf.x_throat as f64;
        let x_hi = nf.x.last().copied().unwrap_or(0.0) as f64 - nf.x_throat as f64;
        let r_max = nf
            .r_wall
            .iter()
            .copied()
            .fold(0.0f32, f32::max) as f64
            * nf.eta.last().copied().unwrap_or(1.0) as f64;
        bounds.expand_radius(add3(tp, scale3(ax, x_lo)), r_max);
        bounds.expand_radius(add3(tp, scale3(ax, x_hi)), r_max);

        let field_names: Vec<JsonValue> = nf
            .fields
            .iter()
            .map(|m| {
                json!({
                    "name": m.name,
                    "unit": m.unit,
                    "group": m.group,
                    "signed": m.signed,
                })
            })
            .collect();

        let fids = select_frame_indices(nf.frames.len(), opts.animate, opts.max_frames);
        let frames: Vec<JsonValue> = fids
            .iter()
            .map(|&fi| {
                let fr = &nf.frames[fi];
                let fields: Vec<JsonValue> = fr.v.iter().map(|qf| bin.push_qfield(qf)).collect();
                json!({
                    "t": sanitize_f64(fr.t),
                    "fields": fields,
                })
            })
            .collect();

        out.push(json!({
            "comp": nf.comp,
            "compId": nf.comp,
            "name": nf.comp,
            "dim3": nf.dim3,
            "axis": nf.axis.map(sanitize_f32),
            "refDir": nf.ref_dir.map(sanitize_f32),
            "throatPos": nf.throat_pos.map(sanitize_f32),
            "xThroat": sanitize_f32(nf.x_throat),
            "rThroat": sanitize_f32(nf.r_throat),
            "mountBody": nf.body,
            "ni": nf.ni,
            "niExt": nf.ni_ext,
            "nj": nf.nj,
            "njExt": nf.nj_ext,
            "nth": nf.nth,
            "x": bin.push_f32(&nf.x),
            "rWall": bin.push_f32(&nf.r_wall),
            "eta": bin.push_f32(&nf.eta),
            "fieldNames": field_names,
            "frames": frames,
        }));
    }
    out
}

// --------------------------------------------------------------------------- 6. WBM / Harmonic Complex 3D Fields

pub(crate) fn pack_wbm_fields(
    res: &CaseResult,
    bin: &mut BinPacker,
    bounds: &mut BoundsAcc,
) -> Vec<JsonValue> {
    let mut out = Vec::new();
    for wf in &res.fields {
        if wf.verts.is_empty() {
            continue;
        }
        for p in &wf.verts {
            bounds.expand([p[0] as f64, p[1] as f64, p[2] as f64]);
        }
        for l in &wf.lines {
            bounds.expand([l[0][0] as f64, l[0][1] as f64, l[0][2] as f64]);
            bounds.expand([l[1][0] as f64, l[1][1] as f64, l[1][2] as f64]);
        }
        for p in &wf.points {
            bounds.expand([p[0] as f64, p[1] as f64, p[2] as f64]);
        }

        let flat_verts: Vec<f32> = wf
            .verts
            .iter()
            .flat_map(|p| p.map(sanitize_f32))
            .collect();
        let flat_tris: Vec<u32> = wf.tris.iter().flat_map(|t| *t).collect();
        let flat_lines: Vec<f32> = wf
            .lines
            .iter()
            .flat_map(|l| {
                [
                    sanitize_f32(l[0][0]),
                    sanitize_f32(l[0][1]),
                    sanitize_f32(l[0][2]),
                    sanitize_f32(l[1][0]),
                    sanitize_f32(l[1][1]),
                    sanitize_f32(l[1][2]),
                ]
            })
            .collect();
        let flat_points: Vec<f32> = wf
            .points
            .iter()
            .flat_map(|p| p.map(sanitize_f32))
            .collect();

        // Preserve NaN values (outside-domain mask in WBM fields).
        let values: Vec<JsonValue> = wf
            .values
            .iter()
            .map(|vf| {
                let re: Vec<f32> = vf.iter().map(|c| c[0]).collect();
                let im: Vec<f32> = vf.iter().map(|c| c[1]).collect();
                json!({
                    "re": bin.push_f32(&re),
                    "im": bin.push_f32(&im),
                })
            })
            .collect();

        let is_pressure = wf.unit.eq_ignore_ascii_case("pa")
            || wf.name.to_ascii_lowercase().contains("pressure");
        let freqs: Vec<f64> = wf.freqs.iter().map(|&f| sanitize_f64(f)).collect();

        out.push(json!({
            "comp": wf.comp,
            "compId": wf.comp,
            "name": wf.comp,
            "fieldName": wf.name,
            "unit": wf.unit,
            "isPressure": is_pressure,
            "freqs": freqs,
            "verts": bin.push_f32(&flat_verts),
            "tris": bin.push_u32(&flat_tris),
            "kinds": bin.push_u8(&wf.kinds),
            "lines": bin.push_f32(&flat_lines),
            "points": bin.push_f32(&flat_points),
            "values": values,
        }));
    }
    out
}
