//! 3D rotor geometry, whirl mode shapes, and unbalance response spectra for `rotor_dynamics`.
//!
//! Emits:
//! * Stepped shaft tube and rigid disk [`Visual::Mesh`] geometry on `NodeSrc::Global`, plus
//!   stationary bearing pedestal [`Visual::Body`] blocks anchored at the shaft frame.
//! * Damped whirl [`Mode`] animations (one full phase cycle of the complex eigenvector
//!   $q(\phi) = \operatorname{Re}(\hat{q}\,e^{j\phi})$ at the operating speed, showing elliptical
//!   forward/backward whirl orbits and gyroscopic disk tilt).
//! * Synchronous unbalance response and bearing transmitted force [`Spectrum`] curves over
//!   running frequency $f = N / 60$ [Hz].

use super::extract::RotorFrame;
use super::fem::{NDOF, RotorModel};
use super::sweep::{Campbell, Response};
use crate::assemble::Visual;
use crate::result::{Mode, Snapshot};
use crate::rom::linalg::C64;
use crate::run::CaseResult;
use crate::scene::NodeSrc;
use crate::wbm_link::Spectrum;
use std::f64::consts::{PI, TAU};
use std::sync::Arc;

const N_CIRC: usize = 16;
const N_PHASE: usize = 24;
const IDENTITY_POSE: [f64; 7] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];

fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn to_f32(p: [f64; 3]) -> [f32; 3] {
    [p[0] as f32, p[1] as f32, p[2] as f32]
}

/// Rest position and modal sensitivity data of one vertex on the rotor mesh.
struct RotorVert {
    station: usize,
    base: [f64; 3],
    /// Local radial offset from the station centerline in world coordinates [m].
    r_off: [f64; 3],
}

/// Builds shaft tube, disk cylinders, and stationary bearing pedestals, plus whirl mode animations.
fn emit_mesh_and_modes(
    comp_id: u32,
    comp_name: &str,
    model: &RotorModel,
    frame: &RotorFrame,
    cb: &Campbell,
    k_op: usize,
    n_modes: usize,
    res: &mut CaseResult,
) {
    // Avoid mutating snapshots paged out to an external ResultStore.
    if res.frames.is_empty() && res.store.is_some() {
        return;
    }
    let n_st = model.z.len();
    if n_st < 2 || model.elems.is_empty() {
        return;
    }
    let z_min = model.z.first().copied().unwrap_or(0.0);
    let z_max = model.z.last().copied().unwrap_or(1.0);
    let length = (z_max - z_min).max(1e-3);

    // Representative outer radius at each station.
    let mut r_shaft = vec![0.0f64; n_st];
    for e in &model.elems {
        let r = 0.5 * e.d_out.max(1e-4);
        if e.n1 < n_st {
            r_shaft[e.n1] = r_shaft[e.n1].max(r);
        }
        if e.n1 + 1 < n_st {
            r_shaft[e.n1 + 1] = r_shaft[e.n1 + 1].max(r);
        }
    }
    let r_fallback = (0.025 * length).max(1e-3);
    for r in &mut r_shaft {
        if *r <= 0.0 {
            *r = r_fallback;
        }
    }

    let station_pt = |z: f64| add3(frame.origin, scale3(frame.ez, z));

    let mut verts: Vec<RotorVert> = Vec::new();
    let mut shaft_tris: Vec<[u32; 3]> = Vec::new();
    let mut shaft_lines: Vec<[u32; 2]> = Vec::new();
    let mut disk_tris: Vec<[u32; 3]> = Vec::new();

    // Shaft outer tube elements.
    for e in &model.elems {
        let i0 = e.n1;
        let i1 = e.n1 + 1;
        if i1 >= n_st {
            continue;
        }
        let r = 0.5 * e.d_out.max(1e-4);
        let p0 = station_pt(model.z[i0]);
        let p1 = station_pt(model.z[i1]);
        let base_idx = verts.len() as u32;
        shaft_lines.push([base_idx, base_idx + N_CIRC as u32]);
        for c in 0..N_CIRC {
            let ang = TAU * c as f64 / N_CIRC as f64;
            let (sn, cs) = ang.sin_cos();
            let r_off = add3(scale3(frame.ex, r * cs), scale3(frame.ey, r * sn));
            verts.push(RotorVert { station: i0, base: add3(p0, r_off), r_off });
        }
        for c in 0..N_CIRC {
            let ang = TAU * c as f64 / N_CIRC as f64;
            let (sn, cs) = ang.sin_cos();
            let r_off = add3(scale3(frame.ex, r * cs), scale3(frame.ey, r * sn));
            verts.push(RotorVert { station: i1, base: add3(p1, r_off), r_off });
        }
        for c in 0..N_CIRC {
            let cn = (c + 1) % N_CIRC;
            let a = base_idx + c as u32;
            let b = base_idx + cn as u32;
            let d = base_idx + (N_CIRC + cn) as u32;
            let e_v = base_idx + (N_CIRC + c) as u32;
            shaft_tris.push([a, b, d]);
            shaft_tris.push([a, d, e_v]);
        }
    }

    // Rigid disks (cylinders sized from polar & diametral inertia when available).
    for disk in &model.disks {
        if disk.node >= n_st {
            continue;
        }
        let r_s = r_shaft[disk.node];
        let r_d = if disk.m > 0.0 && disk.ip > 0.0 {
            (2.0 * disk.ip / disk.m).sqrt().clamp(1.4 * r_s, 0.45 * length)
        } else {
            (3.0 * r_s).min(0.35 * length)
        };
        let h_raw = if disk.m > 0.0 && disk.id > 0.0 {
            (12.0 * (disk.id / disk.m - 0.25 * r_d * r_d)).max(0.0).sqrt()
        } else {
            0.04 * length
        };
        let half_h = 0.5 * h_raw.clamp(0.015 * length, 0.2 * length);
        let pc = station_pt(model.z[disk.node]);
        let p_neg = add3(pc, scale3(frame.ez, -half_h));
        let p_pos = add3(pc, scale3(frame.ez, half_h));

        let idx_c0 = verts.len() as u32;
        verts.push(RotorVert { station: disk.node, base: p_neg, r_off: scale3(frame.ez, -half_h) });
        let idx_c1 = verts.len() as u32;
        verts.push(RotorVert { station: disk.node, base: p_pos, r_off: scale3(frame.ez, half_h) });
        let ring0 = verts.len() as u32;
        for c in 0..N_CIRC {
            let ang = TAU * c as f64 / N_CIRC as f64;
            let (sn, cs) = ang.sin_cos();
            let rad = add3(scale3(frame.ex, r_d * cs), scale3(frame.ey, r_d * sn));
            let ro = add3(rad, scale3(frame.ez, -half_h));
            verts.push(RotorVert { station: disk.node, base: add3(pc, ro), r_off: ro });
        }
        let ring1 = verts.len() as u32;
        for c in 0..N_CIRC {
            let ang = TAU * c as f64 / N_CIRC as f64;
            let (sn, cs) = ang.sin_cos();
            let rad = add3(scale3(frame.ex, r_d * cs), scale3(frame.ey, r_d * sn));
            let ro = add3(rad, scale3(frame.ez, half_h));
            verts.push(RotorVert { station: disk.node, base: add3(pc, ro), r_off: ro });
        }
        for c in 0..N_CIRC {
            let cn = (c + 1) % N_CIRC;
            let a = ring0 + c as u32;
            let b = ring0 + cn as u32;
            let d = ring1 + cn as u32;
            let e_v = ring1 + c as u32;
            disk_tris.push([a, b, d]);
            disk_tris.push([a, d, e_v]);
            disk_tris.push([idx_c0, b, a]);
            disk_tris.push([idx_c1, e_v, d]);
        }
    }

    if verts.is_empty() {
        return;
    }

    let base_node = res.frames.iter().map(|f| f.nodes.len()).max().unwrap_or(0);
    let rest_pts: Vec<[f32; 3]> = verts.iter().map(|v| to_f32(v.base)).collect();
    if res.frames.is_empty() {
        res.frames.push(Snapshot { t: 0.0, bodies: vec![IDENTITY_POSE], nodes: rest_pts.clone(), ..Default::default() });
    } else {
        for f in &mut res.frames {
            if f.nodes.len() < base_node {
                f.nodes.resize(base_node, [0.0; 3]);
            }
            f.nodes.extend_from_slice(&rest_pts);
        }
    }

    let shaft_nodes: Vec<i32> = (0..verts.len()).map(|i| (base_node + i) as i32).collect();
    if !shaft_tris.is_empty() {
        res.visuals.push(Visual::Mesh {
            comp: comp_id,
            src: NodeSrc::Global,
            nodes: Arc::new(shaft_nodes.clone()),
            tris: Arc::new(shaft_tris),
            tri_elem: Arc::new(Vec::new()),
            lines: Arc::new(shaft_lines),
            color: [148, 162, 180],
            name: format!("{comp_name} shaft"),
            stress: None,
            scalar: false,
            efield: None,
            line_radius: 0.0,
        });
    }
    if !disk_tris.is_empty() {
        res.visuals.push(Visual::Mesh {
            comp: comp_id,
            src: NodeSrc::Global,
            nodes: Arc::new(shaft_nodes),
            tris: Arc::new(disk_tris),
            tri_elem: Arc::new(Vec::new()),
            lines: Arc::new(Vec::new()),
            color: [204, 152, 86],
            name: format!("{comp_name} disks"),
            stress: None,
            scalar: false,
            efield: None,
            line_radius: 0.0,
        });
    }

    // Stationary bearing housing blocks anchored at a shared identity pose slot.
    if !model.bearings.is_empty() {
        let static_id = res.frames.iter().map(|f| f.bodies.len()).max().unwrap_or(0);
        for f in &mut res.frames {
            while f.bodies.len() <= static_id {
                f.bodies.push(IDENTITY_POSE);
            }
        }
        for b in &model.bearings {
            if b.node >= n_st {
                continue;
            }
            let r_s = r_shaft[b.node];
            let p_b = station_pt(model.z[b.node]);
            let half = 1.6 * r_s;
            let thick = (0.04 * length).max(1.2 * r_s);
            let dims = [
                (2.0 * half * frame.ex[0]).abs()
                    + (2.0 * half * frame.ey[0]).abs()
                    + (thick * frame.ez[0]).abs(),
                (2.0 * half * frame.ex[1]).abs()
                    + (2.0 * half * frame.ey[1]).abs()
                    + (thick * frame.ez[1]).abs(),
                (2.0 * half * frame.ex[2]).abs()
                    + (2.0 * half * frame.ey[2]).abs()
                    + (thick * frame.ez[2]).abs(),
            ];
            res.visuals.push(Visual::Body {
                id: static_id as i32,
                comp: comp_id,
                shape: 0,
                dims: [dims[0].max(1e-4), dims[1].max(1e-4), dims[2].max(1e-4)],
                offset: p_b,
                color: [108, 120, 134],
                name: format!("{comp_name} bearing {}", b.name),
                surf: None,
            });
        }
    }

    // Whirl mode shape animations at operating speed (one full revolution per mode).
    let base_snap = res.frames[0].clone();
    let vis_amp = 0.08 * length;
    for b in cb.branches.iter().take(n_modes) {
        if b.shape_op.len() != NDOF * n_st {
            continue;
        }
        let freq_hz = b.freq.get(k_op).copied().unwrap_or(0.0);
        if !freq_hz.is_finite() || freq_hz <= 0.0 {
            continue;
        }
        let delta = b.log_dec.get(k_op).copied().unwrap_or(0.0);
        let damping = if delta.is_finite() { delta / (4.0 * PI * PI + delta * delta).sqrt() } else { 0.0 };
        let max_u = (0..n_st)
            .map(|s| b.shape_op[NDOF * s].norm().hypot(b.shape_op[NDOF * s + 1].norm()))
            .fold(0.0f64, f64::max);
        if !(max_u > 1e-30) {
            continue;
        }
        let scale = vis_amp / max_u;
        let mut mode_frames = Vec::with_capacity(N_PHASE);
        for j in 0..N_PHASE {
            let phase = C64::from_polar(1.0, TAU * j as f64 / N_PHASE as f64);
            let mut snap = base_snap.clone();
            snap.t = j as f64 / N_PHASE as f64;
            for (vi, rv) in verts.iter().enumerate() {
                let s = rv.station;
                let u = (b.shape_op[NDOF * s] * phase).re * scale;
                let v = (b.shape_op[NDOF * s + 1] * phase).re * scale;
                let th = (b.shape_op[NDOF * s + 2] * phase).re * scale;
                let ps = (b.shape_op[NDOF * s + 3] * phase).re * scale;
                let trans = add3(scale3(frame.ex, u), scale3(frame.ey, v));
                let omega = add3(scale3(frame.ex, th), scale3(frame.ey, ps));
                let rot_disp = cross3(omega, rv.r_off);
                let p = add3(add3(rv.base, trans), rot_disp);
                snap.nodes[base_node + vi] = to_f32(p);
            }
            mode_frames.push(snap);
        }
        res.modes.push(Mode { freq: freq_hz, damping, eff_mass: [0.0; 3], frames: mode_frames });
    }
}

/// Emits unbalance response and bearing transmitted force curves into `res.spectra`.
fn emit_spectra(
    comp_name: &str,
    model: &RotorModel,
    stations: &[(String, usize)],
    rpm: &[f64],
    resp: &Response,
    res: &mut CaseResult,
) {
    let freq: Vec<f64> = rpm.iter().map(|n| n / 60.0).collect();
    if freq.is_empty() {
        return;
    }
    for (i, (sn, _)) in stations.iter().enumerate() {
        if let Some(amp) = resp.amp.get(i)
            && amp.len() == freq.len()
        {
            let nm = format!("Unbalance response {sn}");
            res.spectra.retain(|s| !(s.comp == comp_name && s.name == nm));
            res.spectra.push(Spectrum {
                comp: comp_name.to_string(),
                name: nm,
                unit: "m".into(),
                freq: freq.clone(),
                data: amp.clone(),
            });
        }
    }
    for (j, b) in model.bearings.iter().enumerate() {
        if let Some(bf) = resp.bearing_force.get(j)
            && bf.len() == freq.len()
        {
            let nm = format!("Bearing force {}", b.name);
            res.spectra.retain(|s| !(s.comp == comp_name && s.name == nm));
            res.spectra.push(Spectrum {
                comp: comp_name.to_string(),
                name: nm,
                unit: "N".into(),
                freq: freq.clone(),
                data: bf.clone(),
            });
        }
    }
}

/// Emits 3D rotor geometry, whirl mode shapes, and (when available) unbalance response spectra.
#[allow(clippy::too_many_arguments)]
pub fn emit(
    comp_id: u32,
    comp_name: &str,
    model: &RotorModel,
    frame: Option<RotorFrame>,
    cb: &Campbell,
    k_op: usize,
    n_modes: usize,
    stations: &[(String, usize)],
    rpm: &[f64],
    resp: Option<&Response>,
    res: &mut CaseResult,
) {
    let rf = frame.unwrap_or_else(|| RotorFrame::new([0.0; 3], [0.0, 0.0, 1.0], [0.0, -9.81, 0.0]));
    emit_mesh_and_modes(comp_id, comp_name, model, &rf, cb, k_op, n_modes, res);
    if let Some(r) = resp {
        emit_spectra(comp_name, model, stations, rpm, r, res);
    }
}
