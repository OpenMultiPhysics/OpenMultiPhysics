//! Host hardware capability detection and fast (< 5 ms) static pre-run resource estimation.
//!
//! Used both by the desktop application (to warn before starting runs that may exhaust RAM,
//! GPU VRAM, or CPU time) and by runtime safeguards (such as adaptive frequency-sweep
//! concurrency in `wbm_link`). Never runs meshing, Chrono assembly, or external helpers.

use crate::assemble::P;
use crate::geom::eval::case_env;
use crate::geom::{
    BoolOpOrMod, ExtrudeTarget, GeomDim, GeomFeature, GeomOp, ImportSource, MeshPreset, ParamEnv, eval_v2, eval_v3,
};
use crate::geom2d::Seg;
use crate::model::{Component, Project, StudyKind, Value};
use std::sync::OnceLock;

const KIB: u64 = 1024;
const MIB: u64 = 1024 * KIB;
const GIB: u64 = 1024 * MIB;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreflightSeverity {
    Ok,
    Caution,
    HighRisk,
}

impl PreflightSeverity {
    fn max(self, other: Self) -> Self {
        match (self, other) {
            (Self::HighRisk, _) | (_, Self::HighRisk) => Self::HighRisk,
            (Self::Caution, _) | (_, Self::Caution) => Self::Caution,
            _ => Self::Ok,
        }
    }
}

#[derive(Clone, Debug)]
pub struct HostCapabilities {
    pub total_ram_bytes: u64,
    pub available_ram_bytes: u64,
    pub logical_cpus: usize,
    pub gpu_name: Option<String>,
    pub gpu_vram_bytes: Option<u64>,
}

#[derive(Clone, Debug, Default)]
pub struct ResourceEstimate {
    pub peak_ram_bytes: u64,
    pub gpu_vram_bytes: u64,
    pub recommended_threads: usize,
    pub estimated_wall_secs: Option<f64>,
    pub primary_driver: String,
}

#[derive(Clone, Debug)]
pub struct PreflightWarning {
    pub severity: PreflightSeverity,
    pub title: String,
    pub detail: String,
    pub mitigation: String,
}

#[derive(Clone, Debug)]
pub struct PreflightAssessment {
    pub host: HostCapabilities,
    pub estimate: ResourceEstimate,
    pub severity: PreflightSeverity,
    pub warnings: Vec<PreflightWarning>,
    pub summary: String,
}

pub fn format_bytes(bytes: u64) -> String {
    if bytes < KIB {
        format!("{bytes} B")
    } else if bytes < MIB {
        format!("{:.1} KB", bytes as f64 / KIB as f64)
    } else if bytes < GIB {
        format!("{:.1} MB", bytes as f64 / MIB as f64)
    } else {
        format!("{:.2} GB", bytes as f64 / GIB as f64)
    }
}

// --------------------------------------------------------------------------- Host OS / GPU probes

use crate::hostprobe::host::os_mem;
#[cfg(target_os = "linux")]
use crate::hostprobe::host::linux_drm_vram_bytes;

#[cfg(not(target_arch = "wasm32"))]
static GPU_PROBE_HOOK: OnceLock<fn() -> (Option<String>, Option<u64>)> = OnceLock::new();

/// Registers the native `wgpu` adapter probe (provided by `omp-render`).
#[cfg(not(target_arch = "wasm32"))]
pub fn register_gpu_probe(probe: fn() -> (Option<String>, Option<u64>)) {
    let _ = GPU_PROBE_HOOK.set(probe);
}

#[cfg(not(target_arch = "wasm32"))]
fn probe_gpu_once() -> (Option<String>, Option<u64>) {
    static GPU_CACHE: OnceLock<(Option<String>, Option<u64>)> = OnceLock::new();
    GPU_CACHE
        .get_or_init(|| {
            if std::env::var_os("OMP_PREFLIGHT_SKIP_GPU").is_some() {
                return (None, None);
            }
            #[allow(unused_mut)]
            let (name, mut vram) = GPU_PROBE_HOOK.get().map(|f| f()).unwrap_or((None, None));
            #[cfg(target_os = "linux")]
            if name.is_some() && !name.as_deref().is_some_and(|n| n.ends_with("(software)")) {
                if let Some(sysfs_vram) = linux_drm_vram_bytes() {
                    vram = Some(vram.map_or(sysfs_vram, |b| b.max(sysfs_vram)));
                }
            }
            (name, vram)
        })
        .clone()
}

#[cfg(target_arch = "wasm32")]
fn probe_gpu_once() -> (Option<String>, Option<u64>) {
    (None, None)
}

/// Live host available RAM in bytes (fast OS query; does not trigger GPU adapter probing).
pub fn available_ram_bytes() -> u64 {
    static TOTAL_RAM: OnceLock<u64> = OnceLock::new();
    let total = *TOTAL_RAM.get_or_init(|| os_mem::total_ram().unwrap_or(8 * GIB));
    os_mem::available_ram(total)
        .unwrap_or_else(|| (total as f64 * 0.65) as u64)
        .min(total)
}

/// Queries host RAM, CPU logical core count, and cached GPU adapter capabilities.
///
/// Static fields (total RAM, CPU count, GPU adapter info) are cached once per process;
/// `available_ram_bytes` is sampled live in microseconds so preflight warnings reflect
/// current memory pressure.
pub fn host_capabilities() -> HostCapabilities {
    static STATIC_HOST: OnceLock<(u64, usize)> = OnceLock::new();
    let &(total_ram_bytes, logical_cpus) = STATIC_HOST.get_or_init(|| {
        let total = os_mem::total_ram().unwrap_or(8 * GIB);
        let cpus = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).max(1);
        (total, cpus)
    });
    let available_ram_bytes = available_ram_bytes().min(total_ram_bytes);
    let (gpu_name, gpu_vram_bytes) = probe_gpu_once();
    HostCapabilities { total_ram_bytes, available_ram_bytes, logical_cpus, gpu_name, gpu_vram_bytes }
}

// --------------------------------------------------------------------------- Static parameter & geometry helpers

fn opt_num(p: &P, key: &str) -> Option<f64> {
    if p.get_opt(key).is_some() { p.num(key).ok().filter(|v| v.is_finite()) } else { None }
}

fn opt_int(p: &P, key: &str) -> Option<i32> {
    if p.get_opt(key).is_some() { p.int(key).ok() } else { None }
}

fn opt_vec3(p: &P, key: &str) -> Option<[f64; 3]> {
    if p.get_opt(key).is_some() { p.vec3(key).ok().filter(|v| v.iter().all(|x| x.is_finite())) } else { None }
}

fn opt_bool(p: &P, key: &str, default: bool) -> bool {
    match p.get_opt(key) {
        Some(Value::Bool(b)) => b,
        _ => default,
    }
}

fn opt_choice(p: &P, key: &str) -> String {
    if p.get_opt(key).is_some() { p.choice(key) } else { String::new() }
}

const MAX_IMPORT_SCAN_BYTES: usize = 6 * 1024 * 1024;
const MAX_IMPORT_B64_BYTES: usize = 8 * 1024 * 1024;

#[derive(Clone, Debug, Default)]
struct AssetGeomStats {
    aabb: Option<([f64; 3], [f64; 3])>,
    volume: Option<f64>,
    area: Option<f64>,
    length: Option<f64>,
    imported_nodes: Option<usize>,
}

impl AssetGeomStats {
    fn size(&self, dim: GeomDim) -> Option<[f64; 3]> {
        let (lo, hi) = self.aabb?;
        let sx = (hi[0] - lo[0]).abs().max(1e-6);
        let sy = (hi[1] - lo[1]).abs().max(1e-6);
        let sz = if dim == GeomDim::D2 { 0.0 } else { (hi[2] - lo[2]).abs().max(1e-6) };
        Some([sx, sy, sz])
    }
}

fn load_small_import_bytes(src: &ImportSource) -> Option<Vec<u8>> {
    if let Some(ref b64) = src.embedded_b64 {
        if b64.len() > MAX_IMPORT_B64_BYTES {
            return None;
        }
        return crate::model::base64_decode(b64);
    }
    if src.path.is_empty() {
        return None;
    }
    let meta = std::fs::metadata(&src.path).ok()?;
    if meta.len() == 0 || meta.len() as usize > MAX_IMPORT_SCAN_BYTES {
        return None;
    }
    std::fs::read(&src.path).ok()
}

fn scan_obj_stats(bytes: &[u8], scale: f64, offset: [f64; 3], record_nodes: bool) -> Option<AssetGeomStats> {
    let text = std::str::from_utf8(bytes).ok()?;
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    let mut verts: Vec<[f64; 3]> = Vec::new();
    let track_tris = bytes.len() <= 4 * 1024 * 1024;
    let mut v_ref: Option<[f64; 3]> = None;
    let mut signed_vol = 0.0f64;
    let mut surf_area = 0.0f64;
    let mut n_verts = 0usize;
    let mut any_tri = false;
    let mut face_idx: Vec<usize> = Vec::new();

    for line in text.lines() {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix("v ") {
            let mut it = rest.split_whitespace();
            let (Some(xs), Some(ys), Some(zs)) = (it.next(), it.next(), it.next()) else {
                continue;
            };
            let (Ok(x), Ok(y), Ok(z)) = (xs.parse::<f64>(), ys.parse::<f64>(), zs.parse::<f64>()) else {
                continue;
            };
            let p = [x * scale + offset[0], y * scale + offset[1], z * scale + offset[2]];
            if !p.iter().all(|v| v.is_finite()) {
                continue;
            }
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
            if v_ref.is_none() {
                v_ref = Some(p);
            }
            n_verts += 1;
            if track_tris {
                verts.push(p);
            }
        } else if track_tris && let Some(rest) = trimmed.strip_prefix("f ") {
            face_idx.clear();
            let nv = verts.len() as i64;
            for tok in rest.split_whitespace() {
                let Some(idx_s) = tok.split('/').next() else {
                    continue;
                };
                let Ok(raw) = idx_s.parse::<i64>() else {
                    continue;
                };
                let idx = if raw < 0 { nv + raw } else { raw - 1 };
                if idx >= 0 && (idx as usize) < verts.len() {
                    face_idx.push(idx as usize);
                }
            }
            if face_idx.len() >= 3
                && let Some(vr) = v_ref
            {
                let a = verts[face_idx[0]];
                let a0 = [a[0] - vr[0], a[1] - vr[1], a[2] - vr[2]];
                for k in 1..face_idx.len() - 1 {
                    let b = verts[face_idx[k]];
                    let c = verts[face_idx[k + 1]];
                    let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
                    let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
                    let cr = [
                        e1[1] * e2[2] - e1[2] * e2[1],
                        e1[2] * e2[0] - e1[0] * e2[2],
                        e1[0] * e2[1] - e1[1] * e2[0],
                    ];
                    let cr_norm = (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt();
                    surf_area += 0.5 * cr_norm;
                    signed_vol += (a0[0] * cr[0] + a0[1] * cr[1] + a0[2] * cr[2]) / 6.0;
                    any_tri = true;
                }
            }
        }
    }

    if n_verts == 0 {
        return None;
    }
    let aabb_vol = ((hi[0] - lo[0]).abs() * (hi[1] - lo[1]).abs() * (hi[2] - lo[2]).abs()).max(1e-18);
    let vol = if any_tri && signed_vol.abs() > 1e-18 {
        Some(signed_vol.abs().min(aabb_vol))
    } else {
        None
    };
    Some(AssetGeomStats {
        aabb: Some((lo, hi)),
        volume: vol,
        area: (any_tri && surf_area > 1e-15).then_some(surf_area),
        length: None,
        imported_nodes: record_nodes.then_some(n_verts),
    })
}

fn scan_stl_stats(bytes: &[u8], scale: f64, offset: [f64; 3], record_nodes: bool) -> Option<AssetGeomStats> {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    let mut v_ref: Option<[f64; 3]> = None;
    let mut signed_vol = 0.0f64;
    let mut surf_area = 0.0f64;
    let mut n_tris = 0usize;

    let mut add_tri = |a: [f64; 3], b: [f64; 3], c: [f64; 3]| {
        if !(a.iter().all(|v| v.is_finite()) && b.iter().all(|v| v.is_finite()) && c.iter().all(|v| v.is_finite())) {
            return;
        }
        for p in [a, b, c] {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        let vr = *v_ref.get_or_insert(a);
        let a0 = [a[0] - vr[0], a[1] - vr[1], a[2] - vr[2]];
        let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let cr = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        surf_area += 0.5 * (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt();
        signed_vol += (a0[0] * cr[0] + a0[1] * cr[1] + a0[2] * cr[2]) / 6.0;
        n_tris += 1;
    };

    let is_ascii =
        bytes.starts_with(b"solid") && String::from_utf8_lossy(&bytes[..bytes.len().min(1000)]).contains("facet");
    if is_ascii {
        let text = std::str::from_utf8(bytes).ok()?;
        let mut tri = [[0.0f64; 3]; 3];
        let mut ti = 0usize;
        for line in text.lines() {
            let trimmed = line.trim_start();
            if let Some(rest) = trimmed.strip_prefix("vertex") {
                let mut it = rest.split_whitespace();
                if let (Some(xs), Some(ys), Some(zs)) = (it.next(), it.next(), it.next())
                    && let (Ok(x), Ok(y), Ok(z)) = (xs.parse::<f64>(), ys.parse::<f64>(), zs.parse::<f64>())
                {
                    tri[ti] = [x * scale + offset[0], y * scale + offset[1], z * scale + offset[2]];
                    ti += 1;
                    if ti == 3 {
                        add_tri(tri[0], tri[1], tri[2]);
                        ti = 0;
                    }
                }
            }
        }
    } else if bytes.len() >= 84 {
        let declared = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
        let max_tris = (bytes.len() - 84) / 50;
        let count = declared.min(max_tris).min(1_000_000);
        let read_f32 = |pos: usize| -> f64 {
            f32::from_le_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]) as f64
        };
        for i in 0..count {
            let base = 84 + i * 50;
            let mut p = [[0.0f64; 3]; 3];
            for v in 0..3 {
                let off = base + 12 + v * 12;
                p[v] = [
                    read_f32(off) * scale + offset[0],
                    read_f32(off + 4) * scale + offset[1],
                    read_f32(off + 8) * scale + offset[2],
                ];
            }
            add_tri(p[0], p[1], p[2]);
        }
    }

    if n_tris == 0 {
        return None;
    }
    let aabb_vol = ((hi[0] - lo[0]).abs() * (hi[1] - lo[1]).abs() * (hi[2] - lo[2]).abs()).max(1e-18);
    let vol = if signed_vol.abs() > 1e-18 { Some(signed_vol.abs().min(aabb_vol)) } else { None };
    Some(AssetGeomStats {
        aabb: Some((lo, hi)),
        volume: vol,
        area: (surf_area > 1e-15).then_some(surf_area),
        length: None,
        // Closed triangle surface has ~n_tris / 2 unique vertices
        imported_nodes: record_nodes.then_some((n_tris / 2).max(4)),
    })
}

fn scan_volume_mesh_nodes(src: &ImportSource) -> Option<usize> {
    let bytes = load_small_import_bytes(src)?;
    let lower = src.path.to_lowercase();
    let text = std::str::from_utf8(&bytes).ok()?;
    if lower.ends_with(".msh") {
        let mut lines = text.lines();
        while let Some(line) = lines.next() {
            if line.trim() == "$Nodes"
                && let Some(hdr) = lines.next()
            {
                let nums: Vec<usize> = hdr.split_whitespace().filter_map(|s| s.parse().ok()).collect();
                if nums.len() == 1 && nums[0] > 0 {
                    return Some(nums[0]);
                } else if nums.len() >= 2 && nums[1] > 0 {
                    return Some(nums[1]);
                }
            }
        }
    } else if lower.ends_with(".bdf") || lower.ends_with(".nas") || lower.ends_with(".dat") {
        let count = text
            .lines()
            .filter(|l| {
                let t = l.trim_start();
                t.len() >= 4
                    && t.as_bytes()[..4].eq_ignore_ascii_case(b"GRID")
                    && (t.len() == 4 || matches!(t.as_bytes()[4], b' ' | b',' | b'*' | b'\t'))
            })
            .count();
        if count > 0 {
            return Some(count);
        }
    } else if lower.ends_with(".vtk") {
        for line in text.lines() {
            let t = line.trim_start();
            if let Some(rest) = t.strip_prefix("POINTS ")
                && let Some(tok) = rest.split_whitespace().next()
                && let Ok(n) = tok.parse::<usize>()
                && n > 0
            {
                return Some(n);
            }
        }
    } else if lower.ends_with(".vtu")
        && let Some(pos) = text.find("NumberOfPoints=\"")
    {
        let tail = &text[pos + "NumberOfPoints=\"".len()..];
        if let Some(end) = tail.find('"')
            && let Ok(n) = tail[..end].parse::<usize>()
            && n > 0
        {
            return Some(n);
        }
    }
    None
}

fn scan_surface_import(src: &ImportSource, record_nodes: bool) -> Option<AssetGeomStats> {
    let lower = src.path.to_lowercase();
    if !(lower.ends_with(".obj") || lower.ends_with(".stl")) {
        return None;
    }
    let bytes = load_small_import_bytes(src)?;
    let scale = if src.scale.is_finite() && src.scale.abs() > 1e-12 { src.scale } else { 1.0 };
    if lower.ends_with(".obj") {
        scan_obj_stats(&bytes, scale, src.offset, record_nodes)
    } else {
        scan_stl_stats(&bytes, scale, src.offset, record_nodes)
    }
}

struct GeomAccum {
    lo: [f64; 3],
    hi: [f64; 3],
    any_box: bool,
    union_vol: f64,
    sub_vol: f64,
    any_vol: bool,
    union_area: f64,
    sub_area: f64,
    any_area: bool,
    total_len: f64,
    any_len: bool,
    imported_nodes: Option<usize>,
}

impl GeomAccum {
    fn new() -> Self {
        Self {
            lo: [f64::INFINITY; 3],
            hi: [f64::NEG_INFINITY; 3],
            any_box: false,
            union_vol: 0.0,
            sub_vol: 0.0,
            any_vol: false,
            union_area: 0.0,
            sub_area: 0.0,
            any_area: false,
            total_len: 0.0,
            any_len: false,
            imported_nodes: None,
        }
    }

    fn add_box(&mut self, bmin: [f64; 3], bmax: [f64; 3]) {
        self.any_box = true;
        for k in 0..3 {
            self.lo[k] = self.lo[k].min(bmin[k]);
            self.hi[k] = self.hi[k].max(bmax[k]);
        }
    }

    fn accum_vol(&mut self, op: BoolOpOrMod, v: f64) {
        if !(v.is_finite() && v > 0.0) {
            return;
        }
        self.any_vol = true;
        match op {
            BoolOpOrMod::Subtract => self.sub_vol += v,
            BoolOpOrMod::Intersect => self.union_vol = if self.union_vol > 0.0 { self.union_vol.min(v) } else { v },
            _ => self.union_vol += v,
        }
    }

    fn accum_area(&mut self, op: BoolOpOrMod, a: f64) {
        if !(a.is_finite() && a > 0.0) {
            return;
        }
        self.any_area = true;
        match op {
            BoolOpOrMod::Subtract => self.sub_area += a,
            BoolOpOrMod::Intersect => self.union_area = if self.union_area > 0.0 { self.union_area.min(a) } else { a },
            _ => self.union_area += a,
        }
    }

    fn scale_by(&mut self, s: f64) {
        if self.any_box {
            for k in 0..3 {
                let mid = 0.5 * (self.lo[k] + self.hi[k]);
                let half = 0.5 * (self.hi[k] - self.lo[k]) * s;
                self.lo[k] = mid - half;
                self.hi[k] = mid + half;
            }
        }
        self.union_vol *= s * s * s;
        self.sub_vol *= s * s * s;
        self.union_area *= s * s;
        self.sub_area *= s * s;
        self.total_len *= s;
    }

    fn into_stats(self) -> AssetGeomStats {
        let volume = if self.any_vol && self.union_vol > 0.0 {
            Some((self.union_vol - self.sub_vol).max(0.05 * self.union_vol))
        } else {
            None
        };
        let area = if self.any_area && self.union_area > 0.0 {
            Some((self.union_area - self.sub_area).max(0.05 * self.union_area))
        } else {
            None
        };
        AssetGeomStats {
            aabb: self.any_box.then_some((self.lo, self.hi)),
            volume,
            area,
            length: (self.any_len && self.total_len > 0.0).then_some(self.total_len),
            imported_nodes: self.imported_nodes,
        }
    }
}

/// Fast AABB, approximate volume/area/length, and pre-meshed node count over a feature list
/// (never meshes or invokes CAD B-rep kernels; scans small embedded/local OBJ/STL/MSH/BDF headers).
fn fast_features_stats(
    project: &Project,
    features: &[GeomFeature],
    env: &ParamEnv,
    depth: u8,
) -> AssetGeomStats {
    let mut acc = GeomAccum::new();

    for feat in features.iter().filter(|f| f.enabled) {
        let is_sub = matches!(feat.op, BoolOpOrMod::Subtract);
        match &feat.shape {
            GeomOp::Transform { scale, .. } => {
                if let Ok(s) = scale.eval_unit(env, "-") {
                    let s = s.abs();
                    if s.is_finite() && s > 1e-9 && (s - 1.0).abs() > 1e-9 {
                        acc.scale_by(s);
                    }
                }
            }
            GeomOp::Box { center, size, rot_deg } => {
                if let (Ok(c), Ok(s)) = (eval_v3(center, env, "m"), eval_v3(size, env, "m")) {
                    let sx = s[0].abs();
                    let sy = s[1].abs();
                    let sz = s[2].abs();
                    acc.accum_vol(feat.op, sx * sy * sz);
                    if !is_sub {
                        let rot = eval_v3(rot_deg, env, "deg").unwrap_or([0.0; 3]);
                        if rot.iter().any(|a| a.abs() > 1e-6) {
                            let r = 0.5 * (sx * sx + sy * sy + sz * sz).sqrt();
                            acc.add_box([c[0] - r, c[1] - r, c[2] - r], [c[0] + r, c[1] + r, c[2] + r]);
                        } else {
                            acc.add_box(
                                [c[0] - 0.5 * sx, c[1] - 0.5 * sy, c[2] - 0.5 * sz],
                                [c[0] + 0.5 * sx, c[1] + 0.5 * sy, c[2] + 0.5 * sz],
                            );
                        }
                    }
                }
            }
            GeomOp::Sphere { center, radius } => {
                if let (Ok(c), Ok(r)) = (eval_v3(center, env, "m"), radius.eval_unit(env, "m")) {
                    let r = r.abs();
                    acc.accum_vol(feat.op, (4.0 / 3.0) * std::f64::consts::PI * r * r * r);
                    if !is_sub {
                        acc.add_box([c[0] - r, c[1] - r, c[2] - r], [c[0] + r, c[1] + r, c[2] + r]);
                    }
                }
            }
            GeomOp::Cylinder { a, b, radius } => {
                if let (Ok(pa), Ok(pb), Ok(r)) =
                    (eval_v3(a, env, "m"), eval_v3(b, env, "m"), radius.eval_unit(env, "m"))
                {
                    let r = r.abs();
                    let len = ((pb[0] - pa[0]).powi(2) + (pb[1] - pa[1]).powi(2) + (pb[2] - pa[2]).powi(2)).sqrt();
                    acc.accum_vol(feat.op, std::f64::consts::PI * r * r * len);
                    if !is_sub {
                        acc.add_box(
                            [pa[0].min(pb[0]) - r, pa[1].min(pb[1]) - r, pa[2].min(pb[2]) - r],
                            [pa[0].max(pb[0]) + r, pa[1].max(pb[1]) + r, pa[2].max(pb[2]) + r],
                        );
                    }
                }
            }
            GeomOp::Cone { a, b, ra, rb } => {
                if let (Ok(pa), Ok(pb), Ok(ra), Ok(rb)) =
                    (eval_v3(a, env, "m"), eval_v3(b, env, "m"), ra.eval_unit(env, "m"), rb.eval_unit(env, "m"))
                {
                    let ra = ra.abs();
                    let rb = rb.abs();
                    let len = ((pb[0] - pa[0]).powi(2) + (pb[1] - pa[1]).powi(2) + (pb[2] - pa[2]).powi(2)).sqrt();
                    acc.accum_vol(feat.op, (std::f64::consts::PI / 3.0) * len * (ra * ra + ra * rb + rb * rb));
                    if !is_sub {
                        let r = ra.max(rb);
                        acc.add_box(
                            [pa[0].min(pb[0]) - r, pa[1].min(pb[1]) - r, pa[2].min(pb[2]) - r],
                            [pa[0].max(pb[0]) + r, pa[1].max(pb[1]) + r, pa[2].max(pb[2]) + r],
                        );
                    }
                }
            }
            GeomOp::Torus { center, major, minor, .. } => {
                if let (Ok(c), Ok(mj), Ok(mn)) =
                    (eval_v3(center, env, "m"), major.eval_unit(env, "m"), minor.eval_unit(env, "m"))
                {
                    let mj = mj.abs();
                    let mn = mn.abs();
                    acc.accum_vol(feat.op, 2.0 * std::f64::consts::PI * std::f64::consts::PI * mj * mn * mn);
                    if !is_sub {
                        let r = mj + mn;
                        acc.add_box([c[0] - r, c[1] - r, c[2] - r], [c[0] + r, c[1] + r, c[2] + r]);
                    }
                }
            }
            GeomOp::Ellipsoid { center, semi } => {
                if let (Ok(c), Ok(s)) = (eval_v3(center, env, "m"), eval_v3(semi, env, "m")) {
                    let sx = s[0].abs();
                    let sy = s[1].abs();
                    let sz = s[2].abs();
                    acc.accum_vol(feat.op, (4.0 / 3.0) * std::f64::consts::PI * sx * sy * sz);
                    if !is_sub {
                        acc.add_box([c[0] - sx, c[1] - sy, c[2] - sz], [c[0] + sx, c[1] + sy, c[2] + sz]);
                    }
                }
            }
            GeomOp::Gear {
                gear_kind,
                tooth_form,
                teeth,
                mate_teeth,
                module_m,
                helix_angle_deg,
                shaft_angle_deg,
                face_width_m,
                profile_shift,
                ha_star,
                hf_star,
                bore_radius_m,
                rim_thickness_m,
                hub_radius_m,
                hub_length_m,
                center,
                rot_deg,
                ..
            } => {
                if let (Ok(c), Ok(m), Ok(b)) =
                    (eval_v3(center, env, "m"), module_m.eval_unit(env, "m"), face_width_m.eval_unit(env, "m"))
                {
                    let m = m.abs();
                    let b = b.abs();
                    let beta = if tooth_form == "Spur" {
                        0.0
                    } else {
                        helix_angle_deg.eval_unit(env, "deg").unwrap_or(0.0).to_radians()
                    };
                    let cos_b = beta.cos().abs().max(0.2);
                    let mt = if gear_kind == "Bevel" { m } else { m / cos_b };
                    let r_pitch = 0.5 * (*teeth as f64) * mt;
                    let x = profile_shift.eval(env).unwrap_or(0.0);
                    let ha = ha_star.eval(env).unwrap_or(1.0);
                    let hf = hf_star.eval(env).unwrap_or(1.25);
                    let r_bore = bore_radius_m.eval_unit(env, "m").unwrap_or(0.0).max(0.0);
                    let rim = {
                        let r = rim_thickness_m.eval_unit(env, "m").unwrap_or(0.0);
                        if r > 0.0 { r } else { 3.0 * m }
                    };
                    let r_hub = hub_radius_m.eval_unit(env, "m").unwrap_or(0.0).max(0.0);
                    let l_hub = hub_length_m.eval_unit(env, "m").unwrap_or(0.0).max(0.0);
                    let r_out = if gear_kind == "Internal" {
                        r_pitch + (hf + x) * m + rim
                    } else if gear_kind == "Bevel" {
                        r_pitch + (ha + x) * m
                    } else {
                        (r_pitch + (ha + x) * m).max(r_hub)
                    };
                    let (z_lo, z_hi) = if gear_kind == "Bevel" {
                        let sigma = shaft_angle_deg.eval_unit(env, "deg").unwrap_or(90.0).to_radians();
                        let ratio = (*mate_teeth as f64) / (*teeth).max(1) as f64;
                        let delta = (sigma.sin() / (ratio + sigma.cos())).atan().clamp(0.05, 1.5);
                        (-hf * m * delta.sin(), b * delta.cos() + ha * m * delta.sin())
                    } else {
                        let hz = 0.5 * b.max(l_hub);
                        (-hz, hz)
                    };
                    let vol = if gear_kind == "Internal" {
                        std::f64::consts::PI * (r_out * r_out - r_pitch * r_pitch).max(0.0) * b
                    } else if gear_kind == "Bevel" {
                        let rb_eff = r_bore.min(r_pitch);
                        0.65 * std::f64::consts::PI * (r_pitch * r_pitch - rb_eff * rb_eff).max(0.0) * b
                    } else {
                        let rb_eff = r_bore.min(r_pitch);
                        std::f64::consts::PI * (r_pitch * r_pitch - rb_eff * rb_eff).max(0.0) * b
                    };
                    acc.accum_vol(feat.op, vol);
                    if !is_sub {
                        let rot = eval_v3(rot_deg, env, "deg").unwrap_or([0.0; 3]);
                        if rot.iter().any(|a| a.abs() > 1e-6) {
                            let r_sph = r_out.hypot(z_lo.abs().max(z_hi.abs()));
                            acc.add_box(
                                [c[0] - r_sph, c[1] - r_sph, c[2] - r_sph],
                                [c[0] + r_sph, c[1] + r_sph, c[2] + r_sph],
                            );
                        } else {
                            acc.add_box(
                                [c[0] - r_out, c[1] - r_out, c[2] + z_lo],
                                [c[0] + r_out, c[1] + r_out, c[2] + z_hi],
                            );
                        }
                    }
                }
            }
            GeomOp::GearRack {
                n_teeth,
                module_m,
                helix_angle_deg,
                face_width_m,
                backing_height_m,
                ha_star,
                hf_star,
                center,
                rot_deg,
                ..
            } => {
                if let (Ok(c), Ok(m), Ok(b), Ok(hb)) = (
                    eval_v3(center, env, "m"),
                    module_m.eval_unit(env, "m"),
                    face_width_m.eval_unit(env, "m"),
                    backing_height_m.eval_unit(env, "m"),
                ) {
                    let m = m.abs();
                    let b = b.abs();
                    let hb = hb.abs();
                    let beta = helix_angle_deg.eval_unit(env, "deg").unwrap_or(0.0).to_radians();
                    let cos_b = beta.cos().abs().max(0.2);
                    let mt = m / cos_b;
                    let pitch_len = (*n_teeth as f64) * std::f64::consts::PI * mt;
                    let total_len = pitch_len + b * beta.tan().abs();
                    let ha = ha_star.eval(env).unwrap_or(1.0) * m;
                    let hf = hf_star.eval(env).unwrap_or(1.25) * m;
                    acc.accum_vol(feat.op, pitch_len * (hb + 0.5 * (ha + hf)) * b);
                    if !is_sub {
                        let rot = eval_v3(rot_deg, env, "deg").unwrap_or([0.0; 3]);
                        if rot.iter().any(|a| a.abs() > 1e-6) {
                            let r_sph = (0.5 * total_len).hypot((hf + hb).max(ha)).hypot(0.5 * b);
                            acc.add_box(
                                [c[0] - r_sph, c[1] - r_sph, c[2] - r_sph],
                                [c[0] + r_sph, c[1] + r_sph, c[2] + r_sph],
                            );
                        } else {
                            acc.add_box(
                                [c[0] - 0.5 * total_len, c[1] - (hf + hb), c[2] - 0.5 * b],
                                [c[0] + 0.5 * total_len, c[1] + ha, c[2] + 0.5 * b],
                            );
                        }
                    }
                }
            }
            GeomOp::Rect { center, size, .. } => {
                if let (Ok(c), Ok(s)) = (eval_v2(center, env, "m"), eval_v2(size, env, "m")) {
                    let sx = s[0].abs();
                    let sy = s[1].abs();
                    acc.accum_area(feat.op, sx * sy);
                    if !is_sub {
                        acc.add_box(
                            [c[0] - 0.5 * sx, c[1] - 0.5 * sy, 0.0],
                            [c[0] + 0.5 * sx, c[1] + 0.5 * sy, 0.0],
                        );
                    }
                }
            }
            GeomOp::Circle { center, radius } => {
                if let (Ok(c), Ok(r)) = (eval_v2(center, env, "m"), radius.eval_unit(env, "m")) {
                    let r = r.abs();
                    acc.accum_area(feat.op, std::f64::consts::PI * r * r);
                    if !is_sub {
                        acc.add_box([c[0] - r, c[1] - r, 0.0], [c[0] + r, c[1] + r, 0.0]);
                    }
                }
            }
            GeomOp::RegularPolygon { center, radius, sides, .. } => {
                if let (Ok(c), Ok(r)) = (eval_v2(center, env, "m"), radius.eval_unit(env, "m")) {
                    let r = r.abs();
                    let n = (*sides).max(3) as f64;
                    acc.accum_area(feat.op, 0.5 * n * r * r * (2.0 * std::f64::consts::PI / n).sin());
                    if !is_sub {
                        acc.add_box([c[0] - r, c[1] - r, 0.0], [c[0] + r, c[1] + r, 0.0]);
                    }
                }
            }
            GeomOp::Ellipse { center, semi, .. } => {
                if let (Ok(c), Ok(s)) = (eval_v2(center, env, "m"), eval_v2(semi, env, "m")) {
                    let sx = s[0].abs();
                    let sy = s[1].abs();
                    acc.accum_area(feat.op, std::f64::consts::PI * sx * sy);
                    if !is_sub {
                        acc.add_box([c[0] - sx, c[1] - sy, 0.0], [c[0] + sx, c[1] + sy, 0.0]);
                    }
                }
            }
            GeomOp::Polygon { pts } => {
                let mut ev: Vec<[f64; 2]> = Vec::with_capacity(pts.len());
                for p in pts {
                    if let Ok(q) = eval_v2(p, env, "m") {
                        ev.push(q);
                        if !is_sub {
                            acc.add_box([q[0], q[1], 0.0], [q[0], q[1], 0.0]);
                        }
                    }
                }
                if ev.len() >= 3 {
                    let mut a2 = 0.0f64;
                    for i in 0..ev.len() {
                        let j = (i + 1) % ev.len();
                        a2 += ev[i][0] * ev[j][1] - ev[j][0] * ev[i][1];
                    }
                    acc.accum_area(feat.op, 0.5 * a2.abs());
                }
            }
            GeomOp::AirfoilNaca { chord, origin, .. } => {
                if let (Ok(ch), Ok(o)) = (chord.eval_unit(env, "m"), eval_v2(origin, env, "m")) {
                    let ch = ch.abs();
                    acc.accum_area(feat.op, 0.08 * ch * ch);
                    if !is_sub {
                        acc.add_box([o[0], o[1] - 0.12 * ch, 0.0], [o[0] + ch, o[1] + 0.12 * ch, 0.0]);
                    }
                }
            }
            GeomOp::Sketch { start, segs, .. } => {
                if let Ok(p0) = eval_v2(start, env, "m") {
                    let mut smin = p0;
                    let mut smax = p0;
                    let mut pt = |q: [f64; 2]| {
                        smin[0] = smin[0].min(q[0]);
                        smin[1] = smin[1].min(q[1]);
                        smax[0] = smax[0].max(q[0]);
                        smax[1] = smax[1].max(q[1]);
                    };
                    for seg in segs {
                        match seg {
                            Seg::Line { to } => pt(*to),
                            Seg::Arc { mid, to } => {
                                pt(*mid);
                                pt(*to);
                            }
                            Seg::Quad { c, to } => {
                                pt(*c);
                                pt(*to);
                            }
                            Seg::Cubic { c1, c2, to } => {
                                pt(*c1);
                                pt(*c2);
                                pt(*to);
                            }
                            Seg::Spline { through } => {
                                for q in through {
                                    pt(*q);
                                }
                            }
                        }
                    }
                    acc.accum_area(feat.op, 0.7 * (smax[0] - smin[0]).abs() * (smax[1] - smin[1]).abs());
                    if !is_sub {
                        acc.add_box([smin[0], smin[1], 0.0], [smax[0], smax[1], 0.0]);
                    }
                }
            }
            GeomOp::Line { a, b } => {
                if let (Ok(pa), Ok(pb)) = (eval_v3(a, env, "m"), eval_v3(b, env, "m")) {
                    let len = ((pb[0] - pa[0]).powi(2) + (pb[1] - pa[1]).powi(2) + (pb[2] - pa[2]).powi(2)).sqrt();
                    acc.total_len += len;
                    acc.any_len = true;
                    if !is_sub {
                        acc.add_box(
                            [pa[0].min(pb[0]), pa[1].min(pb[1]), pa[2].min(pb[2])],
                            [pa[0].max(pb[0]), pa[1].max(pb[1]), pa[2].max(pb[2])],
                        );
                    }
                }
            }
            GeomOp::Arc { center, start, angle_deg, .. } => {
                if let (Ok(c), Ok(s), Ok(ang)) =
                    (eval_v3(center, env, "m"), eval_v3(start, env, "m"), angle_deg.eval_unit(env, "deg"))
                {
                    let r = ((s[0] - c[0]).powi(2) + (s[1] - c[1]).powi(2) + (s[2] - c[2]).powi(2)).sqrt();
                    acc.total_len += r * ang.abs().to_radians();
                    acc.any_len = true;
                    if !is_sub {
                        acc.add_box([c[0] - r, c[1] - r, c[2] - r], [c[0] + r, c[1] + r, c[2] + r]);
                    }
                }
            }
            GeomOp::Helix { center, radius, pitch, turns, .. } => {
                if let (Ok(c), Ok(r), Ok(p), Ok(t)) = (
                    eval_v3(center, env, "m"),
                    radius.eval_unit(env, "m"),
                    pitch.eval_unit(env, "m"),
                    turns.eval_unit(env, "-"),
                ) {
                    let r = r.abs();
                    let t = t.abs();
                    let h_tot = (p * t).abs();
                    let turn_len = (2.0 * std::f64::consts::PI * r).hypot(p);
                    acc.total_len += turn_len * t;
                    acc.any_len = true;
                    if !is_sub {
                        acc.add_box([c[0] - r, c[1] - r, c[2] - h_tot], [c[0] + r, c[1] + r, c[2] + h_tot]);
                    }
                }
            }
            GeomOp::Polyline { pts, closed } => {
                let mut prev: Option<[f64; 3]> = None;
                let mut first: Option<[f64; 3]> = None;
                for p in pts {
                    if let Ok(q) = eval_v3(p, env, "m") {
                        if let Some(pr) = prev {
                            acc.total_len += ((q[0] - pr[0]).powi(2) + (q[1] - pr[1]).powi(2) + (q[2] - pr[2]).powi(2)).sqrt();
                            acc.any_len = true;
                        } else {
                            first = Some(q);
                        }
                        prev = Some(q);
                        if !is_sub {
                            acc.add_box(q, q);
                        }
                    }
                }
                if *closed
                    && let (Some(f), Some(l)) = (first, prev)
                {
                    acc.total_len += ((l[0] - f[0]).powi(2) + (l[1] - f[1]).powi(2) + (l[2] - f[2]).powi(2)).sqrt();
                }
            }
            GeomOp::Spline { ctrl: pts, .. } => {
                let mut prev: Option<[f64; 3]> = None;
                for p in pts {
                    if let Ok(q) = eval_v3(p, env, "m") {
                        if let Some(pr) = prev {
                            acc.total_len += ((q[0] - pr[0]).powi(2) + (q[1] - pr[1]).powi(2) + (q[2] - pr[2]).powi(2)).sqrt();
                            acc.any_len = true;
                        }
                        prev = Some(q);
                        if !is_sub {
                            acc.add_box(q, q);
                        }
                    }
                }
            }
            GeomOp::Extrude2D { profile, origin, dir, .. } => {
                if let Ok(d) = eval_v3(dir, env, "m") {
                    let span = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-6);
                    let prof_stats = if depth < 2 {
                        match profile.as_ref() {
                            ExtrudeTarget::Inline { features: pf } => Some(fast_features_stats(project, pf, env, depth + 1)),
                            ExtrudeTarget::Profile { asset_id, .. } => {
                                project.geometry(*asset_id).map(|pa| fast_features_stats(project, &pa.features, env, depth + 1))
                            }
                        }
                    } else {
                        None
                    };
                    if let Some(ps) = prof_stats
                        && let Some((plo, phi)) = ps.aabb
                    {
                        let o = eval_v3(origin, env, "m").unwrap_or([0.0; 3]);
                        let sx = (phi[0] - plo[0]).abs().max(1e-6);
                        let sy = (phi[1] - plo[1]).abs().max(1e-6);
                        let p_area = ps.area.unwrap_or(sx * sy);
                        acc.accum_vol(feat.op, p_area * span);
                        if !is_sub {
                            acc.add_box(
                                [o[0] + plo[0], o[1] + plo[1], o[2].min(o[2] + d[2])],
                                [o[0] + phi[0], o[1] + phi[1], o[2].max(o[2] + d[2])],
                            );
                            acc.add_box(
                                [o[0] + plo[0] + d[0], o[1] + plo[1] + d[1], o[2] + d[2]],
                                [o[0] + phi[0] + d[0], o[1] + phi[1] + d[1], o[2] + d[2]],
                            );
                        }
                    }
                }
            }
            GeomOp::Revolve2D { profile, angle_deg, .. } => {
                let ang_rad = angle_deg.eval_unit(env, "deg").unwrap_or(360.0).abs().to_radians().clamp(1e-3, 2.0 * std::f64::consts::PI);
                let prof_stats = if depth < 2 {
                    match profile.as_ref() {
                        ExtrudeTarget::Inline { features: pf } => Some(fast_features_stats(project, pf, env, depth + 1)),
                        ExtrudeTarget::Profile { asset_id, .. } => {
                            project.geometry(*asset_id).map(|pa| fast_features_stats(project, &pa.features, env, depth + 1))
                        }
                    }
                } else {
                    None
                };
                if let Some(ps) = prof_stats
                    && let Some((plo, phi)) = ps.aabb
                {
                    let r_max = plo[0].abs().max(phi[0].abs()).max(1e-6);
                    let r_mid = (0.5 * (plo[0].abs() + phi[0].abs())).max(1e-6);
                    let sx = (phi[0] - plo[0]).abs().max(1e-6);
                    let sy = (phi[1] - plo[1]).abs().max(1e-6);
                    let p_area = ps.area.unwrap_or(sx * sy);
                    acc.accum_vol(feat.op, p_area * ang_rad * r_mid);
                    if !is_sub {
                        acc.add_box([-r_max, plo[1], -r_max], [r_max, phi[1], r_max]);
                    }
                }
            }
            GeomOp::SurfaceImport { src } => {
                if let Some(st) = scan_surface_import(src, false) {
                    if let Some(v) = st.volume {
                        acc.accum_vol(feat.op, v);
                    }
                    if let Some(a) = st.area {
                        acc.accum_area(feat.op, a);
                    }
                    if !is_sub
                        && let Some((slo, shi)) = st.aabb
                    {
                        acc.add_box(slo, shi);
                    }
                }
            }
            GeomOp::ShellMeshImport { src } => {
                if let Some(st) = scan_surface_import(src, true) {
                    if let Some(a) = st.area {
                        acc.accum_area(feat.op, a);
                    }
                    if let Some(n) = st.imported_nodes {
                        acc.imported_nodes = Some(acc.imported_nodes.unwrap_or(0).saturating_add(n));
                    }
                    if !is_sub
                        && let Some((slo, shi)) = st.aabb
                    {
                        acc.add_box(slo, shi);
                    }
                }
            }
            GeomOp::VolumeImport { src } => {
                if let Some(n) = scan_volume_mesh_nodes(src) {
                    acc.imported_nodes = Some(acc.imported_nodes.unwrap_or(0).saturating_add(n));
                }
            }
            _ => {}
        }
    }

    acc.into_stats()
}

fn fast_asset_stats(project: &Project, comp: &Component, env: &ParamEnv) -> AssetGeomStats {
    let Some(gr) = &comp.geom else {
        return AssetGeomStats::default();
    };
    let Some(asset) = project.geometry(gr.asset_id) else {
        return AssetGeomStats::default();
    };
    fast_features_stats(project, &asset.features, env, 0)
}

fn asset_size(project: &Project, comp: &Component, env: &ParamEnv, fallback: [f64; 3]) -> [f64; 3] {
    let Some(gr) = &comp.geom else { return fallback };
    let Some(asset) = project.geometry(gr.asset_id) else { return fallback };
    fast_features_stats(project, &asset.features, env, 0).size(asset.dim).unwrap_or(fallback)
}

// --------------------------------------------------------------------------- Domain estimators

struct DomainFootprint {
    ram_bytes: u64,
    gpu_bytes: u64,
    wall_secs: f64,
    driver: String,
    wbm_fe_dofs: usize,
    warnings: Vec<PreflightWarning>,
}

fn known_wbm_fe_example(title: &str) -> Option<([f64; 3], f64, usize, f64, f64)> {
    // (core_half, h, layers, radius, f_max)
    let t = title.to_lowercase();
    if t.contains("cat's eye") || t.contains("cats eye") {
        Some(([0.56, 0.56, 0.56], 0.05, 4, 1.0, 400.0))
    } else if t.contains("engine block") {
        Some(([0.37, 0.30, 0.37], 0.03, 4, 0.64, 600.0))
    } else if t.contains("gearbox") {
        Some(([0.26, 0.35, 0.22], 0.025, 4, 0.5, 800.0))
    } else if t.contains("rigid sphere via fe") {
        Some(([0.36, 0.36, 0.36], 0.03, 4, 0.65, 600.0))
    } else if t.contains("monopole in an fe") {
        Some(([0.30, 0.30, 0.30], 0.03, 5, 0.60, 500.0))
    } else {
        None
    }
}

fn estimate_wbm_fe_footprint(
    core: [f64; 3],
    h: f64,
    layers: usize,
    radius: f64,
    c_sound: f64,
    n_trunc: f64,
    f_max: f64,
    n_freq: usize,
    host: &HostCapabilities,
) -> (usize, u64, f64, bool) {
    let h = h.max(1e-4);
    let layers = layers.max(1);
    let nx = ((2.0 * core[0] / h).round() as usize).max(2);
    let ny = ((2.0 * core[1] / h).round() as usize).max(2);
    let nz = ((2.0 * core[2] / h).round() as usize).max(2);
    let core_grid = (nx + 1) * (ny + 1) * (nz + 1);
    // ~80% of core nodes remain outside typical obstacles; shell adds surface_nodes * layers
    let core_nodes = (core_grid as f64 * 0.80) as usize;
    let shell_base = 2 * (nx * ny + ny * nz + nz * nx) + 2;
    let nfe = core_nodes + shell_base * layers;

    let k_max = 2.0 * std::f64::consts::PI * f_max.max(1.0) / c_sound.max(1.0);
    let n_max = ((n_trunc.max(1.0) * k_max * radius.max(0.1)).ceil() as usize).max(8);
    let n_wb = (n_max + 1) * (n_max + 1);

    let backend = wbm::sparse::Backend::current();
    let is_faer = backend == wbm::sparse::Backend::Faer;
    let nfe_f = nfe as f64;
    let nfe_43 = nfe_f.powf(4.0 / 3.0);

    let rx_bytes = nfe_f * (n_wb + 1) as f64 * 16.0;
    let elem_count = (nx * ny * nz) as f64 * 0.72 + (2 * (nx * ny + ny * nz + nz * nx) * layers) as f64;
    let asm_bytes = elem_count * 64.0 * 32.0;

    let (lu_bytes, dense_mult, sym_bytes, single_solve_secs) = match backend {
        wbm::sparse::Backend::Faer => {
            let lu = 36.0 * nfe_43 * 24.0;
            let sym = 16.0 * nfe_43 * 16.0;
            let t = 0.08 * (nfe_f / 10_000.0).powf(2.1);
            (lu, 1.2, sym, t)
        }
        wbm::sparse::Backend::Accelerate => {
            let lu = 22.0 * nfe_43 * 14.0;
            let sym = 12.0 * nfe_43 * 12.0;
            let t = 0.035 * (nfe_f / 10_000.0).powf(1.8);
            (lu, 2.0, sym, t)
        }
        wbm::sparse::Backend::Pardiso => {
            let lu = 16.0 * nfe_43 * 20.0;
            let sym = 10.0 * nfe_43 * 16.0;
            let t = 0.030 * (nfe_f / 10_000.0).powf(1.7);
            (lu, 2.0, sym, t)
        }
    };

    let per_freq_bytes = lu_bytes + rx_bytes * dense_mult + asm_bytes.max(rx_bytes);
    // Match adaptive concurrency safeguard in wbm/link.rs
    let avail = (host.available_ram_bytes as f64).max(256.0 * MIB as f64);
    let max_by_ram = ((avail * 0.55) / per_freq_bytes.max(1.0)).floor().max(1.0) as usize;
    let conc = if nfe >= 8_000 && 2.0 * per_freq_bytes > avail * 0.75 {
        1
    } else if nfe >= 12_000 && avail < 24.0 * GIB as f64 {
        1
    } else {
        max_by_ram.min(host.logical_cpus.max(1)).min(n_freq.max(1))
    };

    let total_ram = (sym_bytes + per_freq_bytes * conc as f64) as u64;
    let wall = (n_freq.max(1) as f64 / conc as f64).ceil() * (single_solve_secs + 0.04) * (1.0 + n_wb as f64 / 400.0);
    (nfe, total_ram, wall, is_faer)
}

fn estimate_wbm(project: &Project, case: usize, env: &ParamEnv, host: &HostCapabilities) -> Option<DomainFootprint> {
    let wbm_comps: Vec<&Component> = project.components.iter().filter(|c| c.kind == "wbm_acoustics").collect();
    if wbm_comps.is_empty() {
        return None;
    }

    let mut total_ram: u64 = 0;
    let mut total_wall = 0.0;
    let mut max_fe_dofs = 0usize;
    let mut any_faer = false;
    let mut primary = String::new();
    let mut warnings = Vec::new();

    for wc in wbm_comps {
        let wp = P { comp: wc, project, case };
        let mode = opt_choice(&wp, "mode");
        let n_trunc = opt_num(&wp, "n_trunc").unwrap_or(1.5).max(1.0);
        let n_freq = if project.study.kind == StudyKind::Transient {
            opt_int(&wp, "n_freq").unwrap_or(12).clamp(1, 400) as usize
        } else {
            project.study.n_freq.max(1)
        };
        let f_max = if project.study.kind == StudyKind::Transient {
            opt_num(&wp, "f_max").unwrap_or(500.0)
        } else {
            project.study.f_max
        };

        if mode == "Acoustic model built on the map" {
            if let Some(dom) = project.components.iter().find(|c| c.kind == "ac_domain") {
                let dp = P { comp: dom, project, case };
                let region = opt_choice(&dp, "region");
                let c_sound = opt_num(&dp, "c").unwrap_or(340.0);
                if region.contains("FE near field") {
                    let core = opt_vec3(&dp, "fe_core").unwrap_or([0.5, 0.5, 0.5]);
                    let h = opt_num(&dp, "fe_h").unwrap_or(0.05);
                    let layers = opt_int(&dp, "fe_layers").unwrap_or(4).max(1) as usize;
                    let r_given = opt_num(&dp, "radius").unwrap_or(0.0);
                    let r = if r_given > 0.0 {
                        r_given
                    } else {
                        1.05 * (core[0] * core[0] + core[1] * core[1] + core[2] * core[2]).sqrt()
                    };
                    let (nfe, ram, wall, is_faer) =
                        estimate_wbm_fe_footprint(core, h, layers, r, c_sound, n_trunc, f_max, n_freq, host);
                    total_ram = total_ram.saturating_add(ram);
                    total_wall += wall;
                    max_fe_dofs = max_fe_dofs.max(nfe);
                    any_faer |= is_faer;
                    primary = format!("Hybrid FE–WB Acoustics (~{nfe} FE nodes, {n_freq} freqs)");
                } else {
                    let dim3 = opt_choice(&dp, "adim") == "3D";
                    let r = opt_num(&dp, "radius").unwrap_or(1.0).max(0.2);
                    let k = 2.0 * std::f64::consts::PI * f_max / c_sound.max(1.0);
                    let n_wb = if dim3 {
                        let nmax = ((n_trunc * k * r).ceil() as usize).max(8);
                        (nmax + 1) * (nmax + 1)
                    } else {
                        let nmax = ((n_trunc * k * r).ceil() as usize).max(8);
                        (2 * nmax + 1) + 40
                    };
                    let per_freq = 4.0 * 16.0 * (n_wb as f64).powi(2);
                    let conc = host.logical_cpus.min(n_freq).max(1);
                    total_ram = total_ram.saturating_add((per_freq * conc as f64) as u64 + 16 * MIB);
                    total_wall += (n_freq as f64 / conc as f64) * (n_wb as f64 / 500.0).powi(2) * 0.05;
                    if primary.is_empty() {
                        primary = format!("WBM Acoustics (~{n_wb} wave DOFs, {n_freq} freqs)");
                    }
                }
            }
        } else if mode == "WBM example model" {
            let ex_title = opt_choice(&wp, "example");
            if let Some((core, h, layers, r, def_fmax)) = known_wbm_fe_example(&ex_title) {
                let (nfe, ram, wall, is_faer) =
                    estimate_wbm_fe_footprint(core, h, layers, r, 340.0, n_trunc, f_max.max(def_fmax), n_freq, host);
                total_ram = total_ram.saturating_add(ram);
                total_wall += wall;
                max_fe_dofs = max_fe_dofs.max(nfe);
                any_faer |= is_faer;
                primary = format!("Hybrid FE–WB Acoustics (~{nfe} FE nodes, {n_freq} freqs)");
            } else {
                total_ram = total_ram.saturating_add(64 * MIB);
                total_wall += 0.2 * n_freq as f64 / host.logical_cpus.max(1) as f64;
                if primary.is_empty() {
                    primary = format!("WBM Example ({n_freq} freqs)");
                }
            }
        } else if mode.starts_with("Radiation of") {
            let h = opt_num(&wp, "h").unwrap_or(0.03);
            let c_sound = opt_num(&wp, "c").unwrap_or(343.0);
            let mut ext = [0.25, 0.25, 0.25];
            for c in &project.components {
                if matches!(c.kind.as_str(), "fe_solid" | "fe_shell" | "body" | "rigid_body") {
                    let s = asset_size(project, c, env, [0.5, 0.5, 0.5]);
                    ext = [0.5 * s[0], 0.5 * s[1], 0.5 * s[2]];
                    break;
                }
            }
            let core = [ext[0] * 1.3 + 2.0 * h, ext[1] * 1.3 + 2.0 * h, ext[2] * 1.3 + 2.0 * h];
            let r = (core[0] * core[0] + core[1] * core[1] + core[2] * core[2]).sqrt() * 1.05;
            let (nfe, ram, wall, is_faer) =
                estimate_wbm_fe_footprint(core, h, 4, r, c_sound, n_trunc, f_max, n_freq, host);
            total_ram = total_ram.saturating_add(ram);
            total_wall += wall;
            max_fe_dofs = max_fe_dofs.max(nfe);
            any_faer |= is_faer;
            primary = format!("Hybrid FE–WB Radiation (~{nfe} FE nodes, {n_freq} freqs)");
        }
    }

    if any_faer && max_fe_dofs > 15_000 && host.total_ram_bytes < 24 * GIB {
        warnings.push(PreflightWarning {
            severity: PreflightSeverity::HighRisk,
            title: "Large 3D hybrid FE–WB mesh on faer sparse LU".into(),
            detail: format!(
                "Estimated ~{max_fe_dofs} 3D FE–WB nodes using portable faer LU on {} total RAM (estimated peak {}).",
                format_bytes(host.total_ram_bytes),
                format_bytes(total_ram),
            ),
            mitigation: "Increase FE element size fe_h (e.g. 0.06–0.07 m), reduce fe_layers, or run on a host with ≥ 24 GB RAM / Intel MKL Pardiso; the solver will run frequencies sequentially to bound RAM.".into(),
        });
    }

    Some(DomainFootprint {
        ram_bytes: total_ram,
        gpu_bytes: 0,
        wall_secs: total_wall,
        driver: primary,
        wbm_fe_dofs: max_fe_dofs,
        warnings,
    })
}

fn estimate_standalone(project: &Project, _case: usize, _host: &HostCapabilities) -> Option<DomainFootprint> {
    let mk = |ram_mb: u64, wall_secs: f64, driver: &str| {
        Some(DomainFootprint {
            ram_bytes: ram_mb * MIB,
            gpu_bytes: 0,
            wall_secs,
            driver: driver.into(),
            wbm_fe_dofs: 0,
            warnings: Vec::new(),
        })
    };
    if project.study.kind == StudyKind::DcSweep {
        return mk(32, 0.05, "Circuit DC Sweep");
    }
    if crate::soft::cavity_link::soft_only(project) {
        return mk(64, 0.10, "Soft / Superelastic Mechanics");
    }
    if crate::acoustics1d::is_standalone(project) {
        return mk(32, 0.05, "1D Duct Acoustics");
    }
    if crate::electrochem::comps::echem_only(project) {
        return mk(48, 0.20, "Electrochemistry / Aftertreatment");
    }
    if crate::mhd::comps::mhd_only(project) {
        return mk(48, 0.15, "MHD / Point Kinetics");
    }
    if crate::pde::rf_topopt_comps::rf_topopt_only(project) {
        return mk(96, 0.50, "2D RF Waveguide");
    }
    if crate::pde::field2d::pde_only(project) {
        return mk(96, 0.50, "2D FE PDE Field");
    }
    if crate::pde::fvm::model::fvm_only(project) || crate::pde::fvm::twofluid_model::only(project) {
        return mk(128, 1.50, "2D Finite-Volume Flow");
    }
    if crate::pde::solid::model::solid_only(project) {
        return mk(128, 1.00, "2D / RVE Solid Mechanics");
    }
    None
}

fn estimate_cfd_lbm(
    project: &Project,
    case: usize,
    env: &ParamEnv,
    host: &HostCapabilities,
) -> Option<DomainFootprint> {
    if crate::validate::analysis_map::is_topopt_only(project) {
        return None;
    }
    let domains: Vec<&Component> = project
        .components
        .iter()
        .filter(|c| c.kind == "cfd_domain" && !crate::topopt::map_extract::is_wired_to_topopt(project, c.id))
        .collect();
    if domains.is_empty() {
        return None;
    }

    let mut total_gpu: u64 = 0;
    let mut total_ram: u64 = 0;
    let mut total_wall = 0.0;
    let mut total_cells: f64 = 0.0;
    let mut dim_label = "3D";
    let mut max_cells_u64 = 0u64;

    let any_strong = domains.iter().any(|c| opt_int(&P { comp: c, project, case }, "fsi_iter").unwrap_or(1) > 1);
    let n_frames = if project.study.kind == StudyKind::Transient {
        (project.study.t_end / project.study.out_dt.max(project.study.dt).max(1e-9)).ceil().clamp(1.0, 100_000.0)
    } else {
        1.0
    };

    for c in domains {
        let dp = P { comp: c, project, case };
        let dim = opt_choice(&dp, "dim");
        let dim3 = dim.starts_with("3D");
        if !dim3 {
            dim_label = "2D";
        }
        let size = asset_size(project, c, env, [1.0, 1.0, if dim3 { 1.0 } else { 0.0 }]);
        let cells_long = opt_int(&dp, "cells").unwrap_or(160).max(8) as f64;
        let longest = if dim3 { size[0].max(size[1]).max(size[2]) } else { size[0].max(size[1]) }.max(1e-6);
        let dx = longest / cells_long;
        let nx = (size[0] / dx).round().max(4.0);
        let ny = (size[1] / dx).round().max(4.0);
        let nz = if dim3 { (size[2] / dx).round().max(4.0) } else { 1.0 };
        let count = nx * ny * nz;
        total_cells += count;
        max_cells_u64 = max_cells_u64.max(count as u64);

        let q = if !dim3 {
            9.0
        } else if dim.contains("D3Q27") {
            27.0
        } else {
            19.0
        };
        let bpe = match opt_choice(&dp, "precision").as_str() {
            "FP32" => 4.0,
            "FP16S" => 2.0,
            _ => {
                if dim3 {
                    2.0
                } else {
                    4.0
                }
            }
        };
        let thermal = opt_bool(&dp, "thermal", false);
        let fs = opt_bool(&dp, "free_surface", false);
        let passive_t = !thermal && opt_bool(&dp, "passive_t", false);
        let bpc = 29.0
            + q * bpe
            + if thermal { 32.0 } else { 0.0 }
            + if fs { 28.0 } else { 0.0 }
            + if passive_t { 14.0 } else { 0.0 };
        let copies = if any_strong { 2.0 } else { 1.0 };
        let dev_bytes = (copies * count * bpc) as u64;
        total_gpu = total_gpu.saturating_add(dev_bytes);

        let vol_cells = if dim3 { opt_int(&dp, "vol_cells").unwrap_or(50_000).max(0) as f64 } else { 0.0 };
        let host_domain = (count * 12.0 + n_frames * vol_cells * 14.0).min(128.0 * GIB as f64) as u64;
        total_ram = total_ram.saturating_add(host_domain + 64 * MIB);

        let u_ref = opt_num(&dp, "u_ref").unwrap_or(0.0).max(1.0);
        let u_lat = opt_num(&dp, "u_lat").unwrap_or(0.1).clamp(1e-4, 0.25);
        let dt_lbm = (u_lat * dx / u_ref).max(1e-8);
        let steps = if project.study.kind == StudyKind::Transient {
            (project.study.t_end / dt_lbm).ceil().min(2.0e7)
        } else {
            100.0
        };
        let mlups = if host.gpu_vram_bytes.is_some() { 250.0e6 } else { 12.0e6 };
        total_wall += (count * steps) / mlups;
    }

    let cells_str = if total_cells >= 1.0e6 {
        format!("{:.2}M", total_cells / 1.0e6)
    } else if total_cells >= 1.0e3 {
        format!("{:.0}k", total_cells / 1.0e3)
    } else {
        format!("{:.0}", total_cells)
    };
    let mut warnings = Vec::new();
    if let Some(vram) = host.gpu_vram_bytes
        && total_gpu > (vram as f64 * 0.85) as u64
    {
        warnings.push(PreflightWarning {
            severity: PreflightSeverity::HighRisk,
            title: "CFD LBM lattice approaches GPU memory ceiling".into(),
            detail: format!(
                "Estimated {cells_str} {dim_label} LBM cells require ~{} GPU memory (detected GPU limit {}).",
                format_bytes(total_gpu),
                format_bytes(vram),
            ),
            mitigation: "Reduce 'Cells along the longest side' in CFD Fluid Domain or select FP16S precision.".into(),
        });
    } else if max_cells_u64 > 25_000_000 {
        warnings.push(PreflightWarning {
            severity: PreflightSeverity::Caution,
            title: "Very large CFD LBM lattice".into(),
            detail: format!("Lattice has ~{cells_str} cells ({} GPU memory).", format_bytes(total_gpu)),
            mitigation: "Coarsen 'Cells along the longest side' if runtime or memory becomes excessive.".into(),
        });
    }

    Some(DomainFootprint {
        ram_bytes: total_ram,
        gpu_bytes: total_gpu,
        wall_secs: total_wall,
        driver: format!("CFD LBM ({dim_label}, {cells_str} cells)"),
        wbm_fe_dofs: 0,
        warnings,
    })
}

fn fallback_nodes_for_preset(preset: Option<MeshPreset>, default_nodes: f64) -> f64 {
    match preset {
        Some(MeshPreset::VeryCoarse) => 400.0,
        Some(MeshPreset::Coarse) => 1_200.0,
        Some(MeshPreset::Medium) => 3_500.0,
        Some(MeshPreset::Fine) => 10_000.0,
        Some(MeshPreset::VeryFine) => 25_000.0,
        None => default_nodes,
    }
}

fn estimate_fea_and_am_mag(
    project: &Project,
    case: usize,
    env: &ParamEnv,
    host: &HostCapabilities,
) -> Option<DomainFootprint> {
    let mut total_dofs: usize = 0;
    let mut dofs_3d: usize = 0;
    let mut dofs_1d_2d: usize = 0;
    let mut total_fe_nodes: usize = 0;
    let mut total_am_nodes: usize = 0;
    let mut total_mag_2d_elems: usize = 0;
    let mut total_mag_3d_elems: usize = 0;
    let mut total_ram: u64 = 0;
    let mut total_wall = 0.0;
    let mut driver = String::new();

    let is_topopt_only = crate::validate::analysis_map::is_topopt_only(project);
    let is_am_only = crate::am::am_only(project);

    let n_frames: f64 = match project.study.kind {
        StudyKind::Transient => (project.study.t_end / project.study.out_dt.max(project.study.dt).max(1e-9))
            .ceil()
            .clamp(1.0, 100_000.0),
        StudyKind::Frequency => project.study.n_freq.max(1) as f64,
        StudyKind::Modal | StudyKind::Buckling | StudyKind::RandomVibration => (project.study.n_modes.max(1) as f64) * 24.0,
        StudyKind::Static => 2.0,
        _ => 1.0,
    };

    for c in &project.components {
        let p = P { comp: c, project, case };
        match c.kind.as_str() {
            "fe_solid" | "fe_shell" | "fe_line" => {
                // Skip FE donor parts that are not assembled into Chrono FE: TopOpt-only studies
                // and standalone AM/welding workpieces (matching `assemble/pipeline.rs`).
                // Other standalone studies (`soft_only`, `pde_only`, `solid_only`, `mhd_only`, …)
                // are short-circuited earlier by `estimate_standalone`.
                if is_topopt_only
                    || ((is_am_only || crate::validate::analysis_map::is_wired_to_am_analysis(project, c.id))
                        && !crate::am::is_fe_wired_to_live_weld(project, c.id))
                {
                    continue;
                }
                let stats = fast_asset_stats(project, c, env);
                let dim = c
                    .geom
                    .as_ref()
                    .and_then(|gr| project.geometry(gr.asset_id))
                    .map(|a| a.dim)
                    .unwrap_or(GeomDim::D3);
                let mesh_spec = c
                    .geom
                    .as_ref()
                    .and_then(|gr| project.geometry(gr.asset_id))
                    .and_then(|a| a.mesh_spec.as_ref());
                let (preset, shape_s) = mesh_spec
                    .map(|ms| (ms.preset, format!("{:?}", ms.shape)))
                    .unwrap_or((None, String::new()));
                let elem_choice = opt_choice(&p, "element");
                let is_tet10 = shape_s.contains("10") || elem_choice.contains("10");
                let is_hex20 = shape_s.contains("20") || elem_choice.contains("20");
                let order_mult = if is_tet10 { 4.0 } else if is_hex20 { 3.0 } else { 1.0 };

                let nodes = if let Some(n_imp) = stats.imported_nodes {
                    // Pre-meshed VolumeImport / ShellMeshImport already fixes the mesh node count.
                    n_imp.clamp(4, 2_000_000)
                } else if let Some(size) = stats.size(dim) {
                    let lmax = size[0].max(size[1]).max(size[2]).max(1e-6);
                    let h = if let Some(ms) = mesh_spec {
                        match ms.preset {
                            Some(MeshPreset::VeryCoarse) => lmax / 10.0,
                            Some(MeshPreset::Coarse) => lmax / 16.0,
                            Some(MeshPreset::Medium) => lmax / 24.0,
                            Some(MeshPreset::Fine) => lmax / 36.0,
                            Some(MeshPreset::VeryFine) => lmax / 52.0,
                            None => ms.size.max(1e-6),
                        }
                    } else {
                        (lmax / 12.0).max(1e-6)
                    };
                    match c.kind.as_str() {
                        "fe_solid" => {
                            let aabb_vol = (size[0] * size[1] * size[2]).max(1e-18);
                            let vol = stats.volume.unwrap_or(aabb_vol).max(1e-18);
                            let is_hex = elem_choice.contains("Hexa");
                            let base_elems = if is_hex { vol / (h * h * h) } else { vol / (0.118 * h * h * h) };
                            let mut n = if is_hex { base_elems } else { base_elems / 5.0 };
                            // Thin-walled / lattice solids (e.g. hollow stents) have surface-driven vertex counts.
                            if let Some(surf_area) = stats.area {
                                let surf_nodes = surf_area / (0.866 * h * h);
                                n = n.max(surf_nodes);
                            }
                            n *= order_mult;
                            n.clamp(8.0, 2.0e6) as usize
                        }
                        "fe_shell" => {
                            let mut dims = size;
                            dims.sort_by(|a, b| b.total_cmp(a));
                            let area = stats.area.unwrap_or(dims[0] * dims[1]).max(1e-12);
                            ((area / (h * h)) * order_mult).clamp(4.0, 5.0e5) as usize
                        }
                        _ => {
                            let diag = (size[0] * size[0] + size[1] * size[1] + size[2] * size[2]).sqrt();
                            let len = stats.length.unwrap_or(diag).max(1e-6);
                            (len / h).clamp(2.0, 1.0e5) as usize
                        }
                    }
                } else {
                    // Uninspected external CAD / mesh asset: never combine a guessed AABB with a fine explicit h.
                    let base = match c.kind.as_str() {
                        "fe_solid" => fallback_nodes_for_preset(preset, 3_500.0) * order_mult,
                        "fe_shell" => fallback_nodes_for_preset(preset, 1_000.0),
                        _ => 64.0,
                    };
                    base.clamp(4.0, 2.0e6) as usize
                };
                let phys = opt_choice(&p, "physics");
                let dpn = if c.kind == "fe_shell" || c.kind == "fe_line" {
                    6
                } else if phys.starts_with("Scalar field") || phys.starts_with("Thermal (") {
                    1
                } else if phys.starts_with("Thermo-elastic") {
                    4
                } else {
                    3
                };
                let comp_dofs = nodes.saturating_mul(dpn);
                total_fe_nodes = total_fe_nodes.saturating_add(nodes);
                total_dofs = total_dofs.saturating_add(comp_dofs);
                if c.kind == "fe_solid" {
                    dofs_3d = dofs_3d.saturating_add(comp_dofs);
                } else {
                    dofs_1d_2d = dofs_1d_2d.saturating_add(comp_dofs);
                }
                if driver.is_empty() {
                    driver = format!("3D/Structural FEA (~{} DOFs)", total_dofs);
                }
            }
            "weld_process" | "am_lpbf" | "am_quench" => {
                let nx = opt_int(&p, "nx").unwrap_or(16).max(2) as usize;
                let ny = opt_int(&p, "ny").unwrap_or(8).max(2) as usize;
                let nz = opt_int(&p, "nz").unwrap_or(3).max(1) as usize;
                let nodes = (nx + 1) * (ny + 1) * (nz + 1);
                let comp_dofs = nodes * 4;
                total_am_nodes = total_am_nodes.saturating_add(nodes);
                total_dofs = total_dofs.saturating_add(comp_dofs);
                dofs_3d = dofs_3d.saturating_add(comp_dofs);
                driver = format!("AM / Welding 3D FEM (~{nodes} nodes)");
            }
            "mag_domain_3d" | "mag_domain_2d" | "mag_domain_axi" => {
                if is_topopt_only || crate::topopt::map_extract::is_wired_to_topopt(project, c.id) {
                    continue;
                }
                let is_3d = c.kind == "mag_domain_3d";
                let stats = fast_asset_stats(project, c, env);
                let dim = if is_3d { GeomDim::D3 } else { GeomDim::D2 };
                let mesh_spec = c
                    .geom
                    .as_ref()
                    .and_then(|gr| project.geometry(gr.asset_id))
                    .and_then(|a| a.mesh_spec.as_ref());
                let nodes = if let Some(n_imp) = stats.imported_nodes {
                    n_imp.clamp(20, 1_000_000)
                } else if let Some(size) = stats.size(dim) {
                    let h = mesh_spec.map(|ms| ms.size.max(1e-6)).unwrap_or(0.02);
                    if is_3d {
                        let vol = stats.volume.unwrap_or(size[0] * size[1] * size[2]).max(1e-18);
                        (vol / (0.12 * h * h * h) / 4.8).clamp(50.0, 1.0e6) as usize
                    } else {
                        let area = stats.area.unwrap_or(size[0] * size[1]).max(1e-12);
                        (area / (0.43 * h * h)).clamp(20.0, 5.0e5) as usize
                    }
                } else {
                    let preset = mesh_spec.and_then(|ms| ms.preset);
                    fallback_nodes_for_preset(preset, if is_3d { 3_000.0 } else { 1_200.0 }) as usize
                };
                if is_3d {
                    total_mag_3d_elems = total_mag_3d_elems.saturating_add((nodes as f64 * 4.8) as usize);
                } else {
                    total_mag_2d_elems = total_mag_2d_elems.saturating_add(nodes.saturating_mul(2));
                }
                let dpn = if is_3d && opt_choice(&p, "solver").contains("Edge") { 3 } else { 1 };
                let comp_dofs = nodes * dpn;
                total_dofs = total_dofs.saturating_add(comp_dofs);
                if is_3d {
                    dofs_3d = dofs_3d.saturating_add(comp_dofs);
                } else {
                    dofs_1d_2d = dofs_1d_2d.saturating_add(comp_dofs);
                }
                if driver.is_empty() {
                    driver = format!("Magnetics FEA (~{} DOFs)", comp_dofs);
                }
            }
            kind if kind.starts_with("topopt_") => {
                let nx = opt_int(&p, "nx").unwrap_or(60).max(4) as usize;
                let ny = opt_int(&p, "ny").unwrap_or(30).max(4) as usize;
                let nz = opt_int(&p, "nz").unwrap_or(1).max(1) as usize;
                let dofs = nx * ny * nz * if nz > 1 { 3 } else { 2 };
                total_dofs = total_dofs.saturating_add(dofs);
                if nz > 1 {
                    dofs_3d = dofs_3d.saturating_add(dofs);
                } else {
                    dofs_1d_2d = dofs_1d_2d.saturating_add(dofs);
                }
                let evals = opt_int(&p, "max_evals").unwrap_or(40).max(1) as f64;
                total_wall += evals * (dofs as f64 / 20_000.0).powf(1.4) * 0.15;
                driver = format!("Topology Optimization (~{dofs} DOFs)");
            }
            _ => {}
        }
    }

    if total_dofs == 0 {
        return None;
    }

    let solver = project.study.effective_solver();
    let direct = solver.is_direct();
    let dofs_f = total_dofs as f64;
    let sparse_bytes = if direct {
        let b3 = if dofs_3d > 0 { (dofs_3d as f64).powf(4.0 / 3.0) * 260.0 } else { 0.0 };
        let b2 = if dofs_1d_2d > 0 {
            let n2 = dofs_1d_2d as f64;
            n2 * n2.max(2.0).log2() * 64.0
        } else {
            0.0
        };
        (b3 + b2).min(256.0 * GIB as f64)
    } else {
        dofs_f * 4_096.0
    };
    // Recorded 3D snapshot history for FE meshes (~48 B/node structural, ~64 B/node AM/multiphysics)
    // and magnetics field frames (2D MagFrame ~32–48 B/elem, 3D QField Mag3dFrame ~24–32 B/elem).
    let fe_frame_bytes =
        ((total_fe_nodes as f64 * 48.0 + total_am_nodes as f64 * 64.0) * n_frames).min(256.0 * GIB as f64) as u64;
    let mag2d_bpe = if project.study.kind == StudyKind::Frequency { 48.0 } else { 32.0 };
    let mag3d_bpe = if project.study.kind == StudyKind::Frequency { 32.0 } else { 24.0 };
    let mag_frame_bytes = ((total_mag_2d_elems as f64 * mag2d_bpe + total_mag_3d_elems as f64 * mag3d_bpe) * n_frames)
        .min(256.0 * GIB as f64) as u64;
    total_ram = total_ram
        .saturating_add(sparse_bytes as u64 + 64 * MIB)
        .saturating_add(fe_frame_bytes)
        .saturating_add(mag_frame_bytes);

    let steps = match project.study.kind {
        StudyKind::Transient => (project.study.t_end / project.study.dt.max(1e-7)).ceil().clamp(1.0, 50_000.0),
        StudyKind::Frequency => project.study.n_freq.max(1) as f64,
        StudyKind::Modal | StudyKind::RandomVibration => project.study.n_modes.max(1) as f64 * 0.5,
        StudyKind::Static => 4.0,
        _ => 10.0,
    };
    let cores = host.logical_cpus.max(1) as f64;
    let per_step_secs =
        if direct { 0.008 * (dofs_f / 5_000.0).powf(1.6) / cores.sqrt() } else { 0.004 * (dofs_f / 10_000.0) };
    total_wall += steps * per_step_secs;

    Some(DomainFootprint {
        ram_bytes: total_ram,
        gpu_bytes: 0,
        wall_secs: total_wall,
        driver,
        wbm_fe_dofs: 0,
        warnings: Vec::new(),
    })
}

fn estimate_particles(project: &Project, case: usize, host: &HostCapabilities) -> Option<DomainFootprint> {
    let mut ram_bytes: u64 = 0;
    let mut gpu_bytes: u64 = 0;
    let mut wall_secs = 0.0;
    let mut total_particles: u64 = 0;
    let mut driver = String::new();

    let n_frames = if project.study.kind == StudyKind::Transient {
        (project.study.t_end / project.study.out_dt.max(project.study.dt).max(1e-9)).ceil().clamp(1.0, 100_000.0)
    } else {
        1.0
    };
    let cores = host.logical_cpus.max(1) as f64;

    // SPH
    if let Some(dom) = project.components.iter().find(|c| c.kind == "sph_domain") {
        let dp = P { comp: dom, project, case };
        let dim3 = opt_choice(&dp, "dim").starts_with("3D");
        let size = opt_vec3(&dp, "size").unwrap_or([1.0, 0.8, 0.6]);
        let longest = if dim3 { size[0].max(size[1]).max(size[2]) } else { size[0].max(size[1]) }.max(1e-4);
        let detail = opt_choice(&dp, "detail");
        let dx = if detail.contains("dx") || detail.contains("Δx") {
            opt_num(&dp, "dx").unwrap_or(0.025).max(1e-4)
        } else if detail.contains("across") || detail.contains("Custom") {
            longest / opt_int(&dp, "particles_across").unwrap_or(40).clamp(4, 512) as f64
        } else if detail.contains("Draft") {
            longest / if dim3 { 20.0 } else { 50.0 }
        } else if detail.contains("Fine") {
            longest / if dim3 { 48.0 } else { 120.0 }
        } else if detail.contains("Ultra") {
            longest / if dim3 { 64.0 } else { 160.0 }
        } else {
            longest / if dim3 { 32.0 } else { 80.0 }
        };
        let budget = opt_int(&dp, "max_particles").unwrap_or(120_000).max(100) as u64;
        let mut liq_particles = 0.0f64;
        for lc in project.components.iter().filter(|c| c.kind == "sph_liquid") {
            let lp = P { comp: lc, project, case };
            let src = opt_choice(&lp, "source");
            let vol = if src.contains("Sphere") {
                let r = opt_num(&lp, "radius").unwrap_or(0.15);
                if dim3 { 4.189 * r.powi(3) } else { std::f64::consts::PI * r * r }
            } else if src.contains("Cylinder") {
                let r = opt_num(&lp, "radius").unwrap_or(0.15);
                let h = opt_num(&lp, "height").unwrap_or(0.30);
                std::f64::consts::PI * r * r * h
            } else {
                let bs = opt_vec3(&lp, "size").unwrap_or([0.35, 0.55, 0.55]);
                if dim3 { bs[0] * bs[1] * bs[2] } else { bs[0] * bs[1] }
            };
            liq_particles += vol / if dim3 { dx.powi(3) } else { dx * dx };
        }
        if liq_particles < 1.0 {
            liq_particles = (budget as f64) * 0.4;
        }
        let n_fluid = (liq_particles as u64).min(budget);
        let viz_cap = opt_int(&dp, "viz_max_particles").unwrap_or(100_000).max(1000) as u64;
        let n_wall = if dim3 {
            let area = 2.0 * (size[0] * size[1] + size[1] * size[2] + size[0] * size[2]);
            let layers = opt_int(&dp, "boundary_layers").unwrap_or(3).clamp(1, 4) as f64;
            ((area / (dx * dx)) * layers) as u64
        } else {
            ((2.0 * (size[0] + size[1]) / dx) * 3.0) as u64
        };
        let n_tot = n_fluid + n_wall;
        total_particles = total_particles.saturating_add(n_tot);
        let state_bytes = n_tot * 320;
        let frame_bytes = (n_frames as u64).saturating_mul(n_fluid.min(viz_cap)).saturating_mul(16);
        ram_bytes = ram_bytes.saturating_add(state_bytes + frame_bytes.min(64 * GIB));
        let substeps = (project.study.t_end / (0.4 * dx / 10.0)).clamp(10.0, 5.0e6);
        wall_secs += (n_tot as f64 * substeps) / (8.0e6 * cores);
        driver = format!("SPH Fluid (~{} particles)", n_tot);
    }

    // MPM
    for mc in project.components.iter().filter(|c| c.kind == "mpm_domain") {
        let mp = P { comp: mc, project, case };
        let bmin = opt_vec3(&mp, "box_min").unwrap_or([0.0, 0.0, 0.0]);
        let bmax = opt_vec3(&mp, "box_max").unwrap_or([1.0, 1.0, 0.8]);
        let smin = opt_vec3(&mp, "seed_min").unwrap_or([0.35, 0.35, 0.0]);
        let smax = opt_vec3(&mp, "seed_max").unwrap_or([0.65, 0.65, 0.3]);
        let dx = opt_num(&mp, "dx").unwrap_or(0.04).max(1e-4);
        let ppc = opt_int(&mp, "ppc").unwrap_or(8).max(1) as f64;
        let gnx = ((bmax[0] - bmin[0]).abs() / dx).ceil().max(2.0);
        let gny = ((bmax[1] - bmin[1]).abs() / dx).ceil().max(2.0);
        let gnz = ((bmax[2] - bmin[2]).abs() / dx).ceil().max(2.0);
        let grid_nodes = gnx * gny * gnz;
        let sx = ((smax[0] - smin[0]).abs() / dx).max(1.0);
        let sy = ((smax[1] - smin[1]).abs() / dx).max(1.0);
        let sz = ((smax[2] - smin[2]).abs() / dx).max(1.0);
        let parts = (sx * sy * sz * ppc) as u64;
        total_particles = total_particles.saturating_add(parts);
        let mpm_bytes = parts * 176 + (grid_nodes as u64) * 64;
        if opt_choice(&mp, "backend") == "CPU" {
            ram_bytes = ram_bytes.saturating_add(mpm_bytes);
        } else {
            gpu_bytes = gpu_bytes.saturating_add(mpm_bytes);
            ram_bytes = ram_bytes.saturating_add(parts * 64 + 64 * MIB);
        }
        let steps = (project.study.t_end / project.study.dt.max(1e-6)).clamp(10.0, 1.0e6);
        wall_secs += (parts as f64 * steps) / 2.0e7;
        if driver.is_empty() {
            driver = format!("MPM Continuum (~{parts} particles)");
        }
    }

    // Particle clouds & granular beds
    for pc in project.components.iter().filter(|c| c.kind == "particle_cloud") {
        let pp = P { comp: pc, project, case };
        let n = opt_int(&pp, "n").unwrap_or(200).max(1) as u64;
        total_particles = total_particles.saturating_add(n);
        ram_bytes = ram_bytes.saturating_add(n * 256 + (n_frames as u64) * n * 24);
        wall_secs += (n as f64 * (project.study.t_end / project.study.dt.max(1e-6))) / (5.0e6 * cores);
        if driver.is_empty() {
            driver = format!("Particle Cloud ({n} particles)");
        }
    }

    if total_particles == 0 {
        return None;
    }

    Some(DomainFootprint { ram_bytes, gpu_bytes, wall_secs, driver, wbm_fe_dofs: 0, warnings: Vec::new() })
}

fn estimate_baseline_chrono(project: &Project, host: &HostCapabilities) -> DomainFootprint {
    let n_comps = project.components.len().max(1);
    let n_frames = if project.study.kind == StudyKind::Transient {
        (project.study.t_end / project.study.out_dt.max(project.study.dt).max(1e-9)).ceil().clamp(1.0, 200_000.0)
    } else {
        1.0
    };
    let n_steps = if project.study.kind == StudyKind::Transient {
        (project.study.t_end / project.study.dt.max(1e-8)).ceil().clamp(1.0, 2.0e6)
    } else {
        1.0
    };
    let frame_ram = (n_frames * n_comps as f64 * 96.0).min(16.0 * GIB as f64) as u64;
    let base_ram = 48 * MIB + frame_ram;
    let wall = (n_steps * n_comps as f64) / (250_000.0 * (host.logical_cpus.min(4) as f64));
    DomainFootprint {
        ram_bytes: base_ram,
        gpu_bytes: 0,
        wall_secs: wall.max(0.02),
        driver: format!("Multibody system ({n_comps} components)"),
        wbm_fe_dofs: 0,
        warnings: Vec::new(),
    }
}

/// Fast static single-case host RAM estimate in bytes (used by [`crate::run::CasePlan`] for
/// RAM-aware worker concurrency without triggering GPU adapter probing).
pub fn estimate_case_ram_bytes(project: &Project, case: usize) -> u64 {
    let avail = available_ram_bytes();
    let logical_cpus = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).max(1);
    let host = HostCapabilities {
        total_ram_bytes: avail.max(8 * GIB),
        available_ram_bytes: avail,
        logical_cpus,
        gpu_name: None,
        gpu_vram_bytes: None,
    };
    let rooted = project.rooted();
    let resolved = rooted.as_ref().resolve_choice_params(case);
    let proj = resolved.as_ref();
    let env = case_env(&proj.cases, case);

    let mut ram: u64 = 0;
    if let Some(s) = estimate_standalone(proj, case, &host) {
        return s.ram_bytes;
    }
    let mut any = false;
    if let Some(w) = estimate_wbm(proj, case, &env, &host) {
        ram = ram.saturating_add(w.ram_bytes);
        any = true;
    }
    if let Some(c) = estimate_cfd_lbm(proj, case, &env, &host) {
        ram = ram.saturating_add(c.ram_bytes);
        any = true;
    }
    if let Some(f) = estimate_fea_and_am_mag(proj, case, &env, &host) {
        ram = ram.saturating_add(f.ram_bytes);
        any = true;
    }
    if let Some(p) = estimate_particles(proj, case, &host) {
        ram = ram.saturating_add(p.ram_bytes);
        any = true;
    }
    if !any {
        ram = estimate_baseline_chrono(proj, &host).ram_bytes;
    }
    ram
}

/// Estimates RAM, GPU VRAM, CPU thread usage, and approximate wall time for running `project`
/// over `active_cases` (multiplied by `eval_multiplier` for optimization / DOE / Monte Carlo),
/// returning a severity verdict and actionable mitigation warnings.
pub fn assess_run(project: &Project, active_cases: &[usize], eval_multiplier: usize) -> PreflightAssessment {
    let host = host_capabilities();
    let rooted = project.rooted();
    let project = rooted.as_ref();

    let default_case = [0usize];
    let cases_slice: &[usize] = if active_cases.is_empty() { &default_case } else { active_cases };
    let n_cases = cases_slice.len().max(1);
    let eval_mult = eval_multiplier.max(1);

    let mut worst_case_ram: u64 = 0;
    let mut worst_case_gpu: u64 = 0;
    let mut worst_case_wall: f64 = 0.0;
    let mut primary_driver = String::new();
    let mut warnings: Vec<PreflightWarning> = Vec::new();
    let mut has_heavy_wbm_fe = false;

    for &ci in cases_slice.iter().take(16) {
        let resolved = project.resolve_choice_params(ci);
        let proj = resolved.as_ref();
        let env = case_env(&proj.cases, ci);

        let mut footprints = Vec::new();
        if let Some(s) = estimate_standalone(proj, ci, &host) {
            footprints.push(s);
        } else {
            if let Some(w) = estimate_wbm(proj, ci, &env, &host) {
                if w.wbm_fe_dofs > 4_000 {
                    has_heavy_wbm_fe = true;
                }
                footprints.push(w);
            }
            if let Some(c) = estimate_cfd_lbm(proj, ci, &env, &host) {
                footprints.push(c);
            }
            if let Some(f) = estimate_fea_and_am_mag(proj, ci, &env, &host) {
                footprints.push(f);
            }
            if let Some(p) = estimate_particles(proj, ci, &host) {
                footprints.push(p);
            }
            if footprints.is_empty() {
                footprints.push(estimate_baseline_chrono(proj, &host));
            }
        }

        let case_ram: u64 = footprints.iter().map(|f| f.ram_bytes).fold(0u64, u64::saturating_add);
        let case_gpu: u64 = footprints.iter().map(|f| f.gpu_bytes).fold(0u64, u64::saturating_add);
        let case_wall: f64 = footprints.iter().map(|f| f.wall_secs).sum();

        if case_ram >= worst_case_ram {
            worst_case_ram = case_ram;
            if let Some(top) = footprints.iter().max_by_key(|f| f.ram_bytes.saturating_add(f.gpu_bytes)) {
                primary_driver = top.driver.clone();
            }
        }
        worst_case_gpu = worst_case_gpu.max(case_gpu);
        worst_case_wall = worst_case_wall.max(case_wall);

        if warnings.is_empty() {
            for f in footprints {
                warnings.extend(f.warnings);
            }
        }
    }

    let has_cfd = project.components.iter().any(|c| c.kind == "cfd_domain")
        && !crate::validate::analysis_map::is_topopt_only(project)
        && !crate::pde::fvm::model::fvm_only(project)
        && !crate::pde::fvm::twofluid_model::only(project);
    let has_sparse_solver = project.components.iter().any(|c| {
        let k = c.kind.as_str();
        matches!(k, "fe_line" | "fe_shell" | "fe_solid")
            || k.starts_with("mag_domain_")
            || k.starts_with("pde_")
            || k.starts_with("solid_")
            || k.starts_with("wbm_")
    });
    let max_parallel = omp_env::value("OMP_MAX_PARALLEL_CASES")
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n > 0);
    let by_cores = host.logical_cpus.max(1);
    let by_cores_tuned =
        if cfg!(target_os = "macos") && has_sparse_solver { by_cores.min((by_cores / 3).max(1)) } else { by_cores };
    let mut concurrent_workers = if let Some(n) = max_parallel {
        n_cases.min(n).max(1)
    } else if has_cfd || has_heavy_wbm_fe {
        1
    } else {
        n_cases.min(by_cores_tuned).max(1)
    };
    // Match CasePlan's automatic RAM-aware concurrency cap (unless OMP_MAX_PARALLEL_CASES overrides it).
    if max_parallel.is_none() && concurrent_workers > 1 && worst_case_ram > 0 && host.available_ram_bytes > 0 {
        let budget = ((host.available_ram_bytes as f64) * 0.75) as u64;
        let by_ram = ((budget / worst_case_ram) as usize).max(1);
        concurrent_workers = concurrent_workers.min(by_ram);
    }
    let total_batches = (n_cases as f64 / concurrent_workers.max(1) as f64).ceil() * eval_mult as f64;
    let peak_ram_bytes = worst_case_ram.saturating_mul(concurrent_workers as u64);
    let gpu_vram_bytes = worst_case_gpu;
    let estimated_wall_secs = Some((worst_case_wall * total_batches).max(0.01));

    let recommended_threads = if concurrent_workers > 1 {
        (host.logical_cpus / concurrent_workers).max(1)
    } else if has_heavy_wbm_fe && host.logical_cpus >= 4 {
        (host.logical_cpus - 1).max(1)
    } else {
        host.logical_cpus.max(1)
    };

    // Global RAM thresholds
    if peak_ram_bytes > (host.available_ram_bytes as f64 * 0.75) as u64
        || peak_ram_bytes > (host.total_ram_bytes as f64 * 0.60) as u64
    {
        warnings.push(PreflightWarning {
            severity: PreflightSeverity::HighRisk,
            title: "Estimated memory exceeds safe host RAM limit".into(),
            detail: format!(
                "Estimated peak RAM is {} against {} available ({} total).",
                format_bytes(peak_ram_bytes),
                format_bytes(host.available_ram_bytes),
                format_bytes(host.total_ram_bytes),
            ),
            mitigation: "Coarsen mesh/grid resolution, reduce active parallel cases or frequency points, or close other memory-heavy applications.".into(),
        });
    } else if peak_ram_bytes > (host.available_ram_bytes as f64 * 0.45) as u64
        || peak_ram_bytes > (host.total_ram_bytes as f64 * 0.40) as u64
    {
        warnings.push(PreflightWarning {
            severity: PreflightSeverity::Caution,
            title: "Substantial host memory usage expected".into(),
            detail: format!(
                "Estimated peak RAM is {} ({:.0}% of {} available).",
                format_bytes(peak_ram_bytes),
                100.0 * peak_ram_bytes as f64 / host.available_ram_bytes.max(1) as f64,
                format_bytes(host.available_ram_bytes),
            ),
            mitigation: "Consider coarsening mesh resolution or reducing active cases if memory pressure rises.".into(),
        });
    }

    // Global GPU VRAM threshold (if not already emitted by CFD estimator)
    if let Some(vram) = host.gpu_vram_bytes
        && vram > 0
        && gpu_vram_bytes > 0
    {
        let already_gpu_warned = warnings.iter().any(|w| w.title.contains("GPU memory"));
        if !already_gpu_warned && gpu_vram_bytes > (vram as f64 * 0.85) as u64 {
            warnings.push(PreflightWarning {
                severity: PreflightSeverity::HighRisk,
                title: "Estimated GPU memory exceeds 85% of detected capacity".into(),
                detail: format!(
                    "Estimated GPU VRAM demand is {} vs {} detected{}.",
                    format_bytes(gpu_vram_bytes),
                    format_bytes(vram),
                    host.gpu_name.as_deref().map(|n| format!(" on {n}")).unwrap_or_default(),
                ),
                mitigation: "Coarsen CFD/MPM grid resolution or switch MPM backend to CPU.".into(),
            });
        } else if !already_gpu_warned && gpu_vram_bytes > (vram as f64 * 0.65) as u64 {
            warnings.push(PreflightWarning {
                severity: PreflightSeverity::Caution,
                title: "High GPU memory usage expected".into(),
                detail: format!(
                    "Estimated GPU VRAM demand is {} vs {} detected.",
                    format_bytes(gpu_vram_bytes),
                    format_bytes(vram),
                ),
                mitigation: "Close other GPU-accelerated applications or coarsen grid resolution if needed.".into(),
            });
        }
    }

    // Wall-time threshold
    if let Some(secs) = estimated_wall_secs {
        if secs > 300.0 {
            warnings.push(PreflightWarning {
                severity: PreflightSeverity::HighRisk,
                title: "Long simulation wall time expected".into(),
                detail: format!(
                    "Estimated runtime is ~{:.0} s ({:.1} min) across {n_cases} case(s) × {eval_mult} evaluation(s).",
                    secs,
                    secs / 60.0
                ),
                mitigation: "Reduce end time / frequency points / evaluation count, or coarsen mesh resolution.".into(),
            });
        } else if secs > 90.0 {
            warnings.push(PreflightWarning {
                severity: PreflightSeverity::Caution,
                title: "Moderately long simulation expected".into(),
                detail: format!("Estimated runtime is ~{:.0} s.", secs),
                mitigation: "Use fewer sweep points or a coarser mesh for quick exploratory runs.".into(),
            });
        }
    }

    let severity = warnings.iter().fold(PreflightSeverity::Ok, |acc, w| acc.max(w.severity));

    let gpu_part =
        if gpu_vram_bytes > 0 { format!(", {} GPU VRAM", format_bytes(gpu_vram_bytes)) } else { String::new() };
    let time_part = estimated_wall_secs
        .map(|s| if s < 1.0 { format!("{:.2} s", s) } else { format!("{:.1} s", s) })
        .unwrap_or_else(|| "n/a".into());
    let summary = match severity {
        PreflightSeverity::Ok => format!(
            "OK — {primary_driver}: ~{} RAM{gpu_part}, ~{time_part} ({recommended_threads} threads)",
            format_bytes(peak_ram_bytes),
        ),
        PreflightSeverity::Caution => {
            format!("Caution — {primary_driver}: ~{} RAM{gpu_part}, ~{time_part}", format_bytes(peak_ram_bytes),)
        }
        PreflightSeverity::HighRisk => {
            format!("High risk — {primary_driver}: ~{} RAM{gpu_part}, ~{time_part}", format_bytes(peak_ram_bytes),)
        }
    };

    PreflightAssessment {
        host,
        estimate: ResourceEstimate {
            peak_ram_bytes,
            gpu_vram_bytes,
            recommended_threads,
            estimated_wall_secs,
            primary_driver,
        },
        severity,
        warnings,
        summary,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_bytes_scales_cleanly() {
        assert_eq!(format_bytes(512), "512 B");
        assert_eq!(format_bytes(2048), "2.0 KB");
        assert_eq!(format_bytes(5 * MIB), "5.0 MB");
        assert_eq!(format_bytes(3 * GIB / 2), "1.50 GB");
    }

    #[test]
    fn host_capabilities_reports_positive_ram_and_cpus() {
        let h = host_capabilities();
        assert!(h.total_ram_bytes > 0);
        assert!(h.available_ram_bytes <= h.total_ram_bytes);
        assert!(h.logical_cpus >= 1);
    }

    #[test]
    fn fe_and_mag_estimates_scale_with_recorded_frame_count() {
        let mut fe_few = Project::default();
        fe_few.study.kind = StudyKind::Transient;
        fe_few.study.t_end = 1.0;
        fe_few.study.dt = 1e-3;
        fe_few.study.out_dt = 0.1; // ~10 frames
        fe_few.add("fe_solid", [0.0, 0.0]);

        let mut fe_many = fe_few.clone();
        fe_many.study.out_dt = 1e-3; // ~1000 frames

        let ram_fe_few = estimate_case_ram_bytes(&fe_few, 0);
        let ram_fe_many = estimate_case_ram_bytes(&fe_many, 0);
        assert!(
            ram_fe_many > ram_fe_few,
            "expected FE RAM estimate to grow with frame count ({ram_fe_many} vs {ram_fe_few})"
        );

        let mut mag_few = Project::default();
        mag_few.study.kind = StudyKind::Transient;
        mag_few.study.t_end = 1.0;
        mag_few.study.dt = 1e-3;
        mag_few.study.out_dt = 0.1; // ~10 frames
        mag_few.add("mag_domain_3d", [0.0, 0.0]);

        let mut mag_many = mag_few.clone();
        mag_many.study.out_dt = 1e-3; // ~1000 frames

        let ram_mag_few = estimate_case_ram_bytes(&mag_few, 0);
        let ram_mag_many = estimate_case_ram_bytes(&mag_many, 0);
        assert!(
            ram_mag_many > ram_mag_few,
            "expected magnetics RAM estimate to grow with frame count ({ram_mag_many} vs {ram_mag_few})"
        );
    }

    #[test]
    fn imported_stent_surface_and_standalone_soft_stay_realistic() {
        use crate::fe::ElemShape;
        use crate::geom::{GeomFeature, GeomRef, GeometryAsset, MeshSpec};
        use crate::soft::cavity_link::laser_cut_stent_obj;

        let obj_bytes = laser_cut_stent_obj(0.008, 0.025, 0.00018, 0.00014, 6, 10);
        let src = ImportSource::from_embedded("stent.obj", &obj_bytes);
        let asset = GeometryAsset {
            id: 1,
            name: "Stent".into(),
            dim: GeomDim::D3,
            features: vec![GeomFeature {
                id: 1,
                name: "Stent".into(),
                enabled: true,
                op: BoolOpOrMod::Union,
                region: None,
                shape: GeomOp::SurfaceImport { src },
            }],
            mesh_spec: Some(MeshSpec {
                shape: ElemShape::Tet4,
                size: 0.0002,
                min_size: 0.0001,
                growth: 1.3,
                preset: None,
                ..Default::default()
            }),
            next_feature_id: 2,
            ..Default::default()
        };

        // 1) Solved as a real 3D FE solid: must use the OBJ's real millimeter volume/surface,
        //    not a 0.4x0.2x0.2 m fallback block (which previously blew up to 256 GB/case).
        let mut solved = Project::default();
        solved.study.kind = StudyKind::Static;
        let aid = solved.add_geometry(asset);
        let cid = solved.add("fe_solid", [0.0, 0.0]);
        solved.comp_mut(cid).unwrap().geom = Some(GeomRef { asset_id: aid, ..Default::default() });
        let solved_ram = estimate_case_ram_bytes(&solved, 0);
        assert!(
            solved_ram < 2 * GIB,
            "real FE stent estimate should be well under 2 GiB, got {}",
            format_bytes(solved_ram)
        );

        // 2) Wired to standalone soft_nitinol_stent: FE part is visual-only, must stay tiny (~64 MB).
        let mut standalone = solved.clone();
        let sid = standalone.add("soft_nitinol_stent", [200.0, 0.0]);
        standalone.connect((cid, "all"), (sid, "part"));
        let assess = assess_run(&standalone, &[0, 1], 1);
        assert!(
            assess.estimate.peak_ram_bytes < 512 * MIB,
            "standalone soft stent estimate should be < 512 MiB, got {}",
            format_bytes(assess.estimate.peak_ram_bytes)
        );
        assert_eq!(assess.severity, PreflightSeverity::Ok);
    }

    #[test]
    fn volume_import_and_unreadable_cad_avoid_fallback_explosion() {
        use crate::fe::ElemShape;
        use crate::geom::{GeomFeature, GeomRef, GeometryAsset, MeshSpec};

        // Pre-meshed Gmsh v2 .msh with 120 nodes and fine mesh_spec.size = 0.0002.
        let msh = "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n120\n$EndNodes\n";
        let src_msh = ImportSource::from_embedded("tiny.msh", msh.as_bytes());
        let mut p_msh = Project::default();
        p_msh.study.kind = StudyKind::Static;
        let aid = p_msh.add_geometry(GeometryAsset {
            id: 1,
            name: "TinyMsh".into(),
            dim: GeomDim::D3,
            features: vec![GeomFeature {
                id: 1,
                name: "Msh".into(),
                enabled: true,
                op: BoolOpOrMod::Union,
                region: None,
                shape: GeomOp::VolumeImport { src: src_msh },
            }],
            mesh_spec: Some(MeshSpec { shape: ElemShape::Tet4, size: 0.0002, min_size: 0.0001, ..Default::default() }),
            ..Default::default()
        });
        let cid = p_msh.add("fe_solid", [0.0, 0.0]);
        p_msh.comp_mut(cid).unwrap().geom = Some(GeomRef { asset_id: aid, ..Default::default() });
        let ram_msh = estimate_case_ram_bytes(&p_msh, 0);
        assert!(ram_msh < 256 * MIB, "120-node VolumeImport should be < 256 MiB, got {}", format_bytes(ram_msh));

        // Unreadable external .step with fine mesh_spec.size = 0.0002 must not divide a fallback block by h^3.
        let mut p_step = Project::default();
        p_step.study.kind = StudyKind::Static;
        let aid2 = p_step.add_geometry(GeometryAsset {
            id: 1,
            name: "ExtStep".into(),
            dim: GeomDim::D3,
            features: vec![GeomFeature {
                id: 1,
                name: "Step".into(),
                enabled: true,
                op: BoolOpOrMod::Union,
                region: None,
                shape: GeomOp::SurfaceImport { src: ImportSource::from_path("/nonexistent/part.step") },
            }],
            mesh_spec: Some(MeshSpec { shape: ElemShape::Tet4, size: 0.0002, min_size: 0.0001, ..Default::default() }),
            ..Default::default()
        });
        let cid2 = p_step.add("fe_solid", [0.0, 0.0]);
        p_step.comp_mut(cid2).unwrap().geom = Some(GeomRef { asset_id: aid2, ..Default::default() });
        let ram_step = estimate_case_ram_bytes(&p_step, 0);
        assert!(ram_step < 512 * MIB, "external STEP fallback should be < 512 MiB, got {}", format_bytes(ram_step));
    }
}
