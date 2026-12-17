//! Host hardware capability detection and fast (< 5 ms) static pre-run resource estimation.
//!
//! Used both by the desktop application (to warn before starting runs that may exhaust RAM,
//! GPU VRAM, or CPU time) and by runtime safeguards (such as adaptive frequency-sweep
//! concurrency in `wbm_link`). Never runs meshing, Chrono assembly, or external helpers.

use crate::assemble::P;
use crate::geom::eval::case_env;
use crate::geom::{BoolOpOrMod, GeomDim, GeomOp, GeometryAsset, MeshPreset, ParamEnv, eval_v2, eval_v3};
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

#[cfg(target_os = "macos")]
mod os_mem {
    use std::ffi::CStr;

    fn sysctl_u64(name: &CStr) -> Option<u64> {
        let mut val: u64 = 0;
        let mut len = std::mem::size_of::<u64>();
        let rc = unsafe {
            libc::sysctlbyname(
                name.as_ptr(),
                (&mut val as *mut u64).cast::<libc::c_void>(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        (rc == 0 && len == std::mem::size_of::<u64>() && val > 0).then_some(val)
    }

    pub fn total_ram() -> Option<u64> {
        sysctl_u64(c"hw.memsize")
    }

    #[allow(deprecated)]
    pub fn available_ram(total: u64) -> Option<u64> {
        unsafe {
            let page_size = libc::sysconf(libc::_SC_PAGESIZE);
            if page_size <= 0 {
                return None;
            }
            let mut vm: libc::vm_statistics64 = std::mem::zeroed();
            let mut count = libc::HOST_VM_INFO64_COUNT;
            let host = libc::mach_host_self();
            let rc = libc::host_statistics64(
                host,
                libc::HOST_VM_INFO64,
                (&mut vm as *mut libc::vm_statistics64).cast::<libc::integer_t>(),
                &mut count,
            );
            if rc == libc::KERN_SUCCESS {
                let avail_pages = (vm.free_count as u64)
                    .saturating_add(vm.inactive_count as u64)
                    .saturating_add(vm.purgeable_count as u64);
                Some(avail_pages.saturating_mul(page_size as u64).min(total))
            } else {
                None
            }
        }
    }
}

#[cfg(target_os = "linux")]
mod os_mem {
    fn parse_proc_meminfo() -> Option<(u64, u64)> {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        let mut total_kb: Option<u64> = None;
        let mut avail_kb: Option<u64> = None;
        let mut free_kb: u64 = 0;
        let mut buffers_kb: u64 = 0;
        let mut cached_kb: u64 = 0;
        for line in text.lines() {
            let Some((key, rest)) = line.split_once(':') else { continue };
            let Some(kb) = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok()) else {
                continue;
            };
            match key.trim() {
                "MemTotal" => total_kb = Some(kb),
                "MemAvailable" => avail_kb = Some(kb),
                "MemFree" => free_kb = kb,
                "Buffers" => buffers_kb = kb,
                "Cached" => cached_kb = kb,
                _ => {}
            }
        }
        let total = total_kb?.saturating_mul(1024);
        let avail = avail_kb
            .unwrap_or_else(|| free_kb.saturating_add(buffers_kb).saturating_add(cached_kb))
            .saturating_mul(1024)
            .min(total);
        (total > 0).then_some((total, avail))
    }

    pub fn total_ram() -> Option<u64> {
        if let Some((t, _)) = parse_proc_meminfo() {
            return Some(t);
        }
        unsafe {
            let pages = libc::sysconf(libc::_SC_PHYS_PAGES);
            let page_size = libc::sysconf(libc::_SC_PAGESIZE);
            (pages > 0 && page_size > 0).then(|| (pages as u64).saturating_mul(page_size as u64))
        }
    }

    pub fn available_ram(total: u64) -> Option<u64> {
        if let Some((_, a)) = parse_proc_meminfo() {
            return Some(a.min(total));
        }
        unsafe {
            let pages = libc::sysconf(libc::_SC_AVPHYS_PAGES);
            let page_size = libc::sysconf(libc::_SC_PAGESIZE);
            (pages > 0 && page_size > 0).then(|| (pages as u64).saturating_mul(page_size as u64).min(total))
        }
    }
}

#[cfg(target_os = "windows")]
mod os_mem {
    #[repr(C)]
    #[allow(non_snake_case)]
    struct MemoryStatusEx {
        dwLength: u32,
        dwMemoryLoad: u32,
        ullTotalPhys: u64,
        ullAvailPhys: u64,
        ullTotalPageFile: u64,
        ullAvailPageFile: u64,
        ullTotalVirtual: u64,
        ullAvailVirtual: u64,
        ullAvailExtendedVirtual: u64,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(lpBuffer: *mut MemoryStatusEx) -> i32;
    }

    fn query() -> Option<(u64, u64)> {
        let mut st = MemoryStatusEx {
            dwLength: std::mem::size_of::<MemoryStatusEx>() as u32,
            dwMemoryLoad: 0,
            ullTotalPhys: 0,
            ullAvailPhys: 0,
            ullTotalPageFile: 0,
            ullAvailPageFile: 0,
            ullTotalVirtual: 0,
            ullAvailVirtual: 0,
            ullAvailExtendedVirtual: 0,
        };
        let ok = unsafe { GlobalMemoryStatusEx(&mut st) };
        (ok != 0 && st.ullTotalPhys > 0).then_some((st.ullTotalPhys, st.ullAvailPhys.min(st.ullTotalPhys)))
    }

    pub fn total_ram() -> Option<u64> {
        query().map(|(t, _)| t)
    }

    pub fn available_ram(total: u64) -> Option<u64> {
        query().map(|(_, a)| a.min(total))
    }
}

#[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
mod os_mem {
    pub fn total_ram() -> Option<u64> {
        #[cfg(unix)]
        {
            unsafe {
                let pages = libc::sysconf(libc::_SC_PHYS_PAGES);
                let page_size = libc::sysconf(libc::_SC_PAGESIZE);
                (pages > 0 && page_size > 0).then(|| (pages as u64).saturating_mul(page_size as u64))
            }
        }
        #[cfg(not(unix))]
        {
            None
        }
    }

    pub fn available_ram(total: u64) -> Option<u64> {
        Some((total as f64 * 0.65) as u64)
    }
}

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

#[cfg(target_os = "linux")]
fn linux_drm_vram_bytes() -> Option<u64> {
    let entries = std::fs::read_dir("/sys/class/drm").ok()?;
    let mut best: Option<u64> = None;
    for entry in entries.flatten() {
        let p = entry.path().join("device/mem_info_vram_total");
        if let Ok(text) = std::fs::read_to_string(p)
            && let Ok(bytes) = text.trim().parse::<u64>()
            && bytes > 0
        {
            best = Some(best.map_or(bytes, |prev| prev.max(bytes)));
        }
    }
    best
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

/// Fast AABB `[lo, hi]` over primitive features of a `GeometryAsset` (never meshes or evaluates CAD B-reps).
fn fast_asset_aabb(asset: &GeometryAsset, env: &ParamEnv) -> Option<([f64; 3], [f64; 3])> {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    let mut any = false;
    let mut add_box = |bmin: [f64; 3], bmax: [f64; 3]| {
        any = true;
        for k in 0..3 {
            lo[k] = lo[k].min(bmin[k]);
            hi[k] = hi[k].max(bmax[k]);
        }
    };
    for feat in asset.features.iter().filter(|f| f.enabled) {
        if matches!(feat.op, BoolOpOrMod::Subtract) {
            continue;
        }
        match &feat.shape {
            GeomOp::Box { center, size, rot_deg } => {
                if let (Ok(c), Ok(s)) = (eval_v3(center, env, "m"), eval_v3(size, env, "m")) {
                    let rot = eval_v3(rot_deg, env, "deg").unwrap_or([0.0; 3]);
                    if rot.iter().any(|a| a.abs() > 1e-6) {
                        let r = 0.5 * (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt();
                        add_box([c[0] - r, c[1] - r, c[2] - r], [c[0] + r, c[1] + r, c[2] + r]);
                    } else {
                        add_box(
                            [c[0] - 0.5 * s[0].abs(), c[1] - 0.5 * s[1].abs(), c[2] - 0.5 * s[2].abs()],
                            [c[0] + 0.5 * s[0].abs(), c[1] + 0.5 * s[1].abs(), c[2] + 0.5 * s[2].abs()],
                        );
                    }
                }
            }
            GeomOp::Sphere { center, radius } => {
                if let (Ok(c), Ok(r)) = (eval_v3(center, env, "m"), radius.eval_unit(env, "m")) {
                    let r = r.abs();
                    add_box([c[0] - r, c[1] - r, c[2] - r], [c[0] + r, c[1] + r, c[2] + r]);
                }
            }
            GeomOp::Cylinder { a, b, radius } => {
                if let (Ok(pa), Ok(pb), Ok(r)) =
                    (eval_v3(a, env, "m"), eval_v3(b, env, "m"), radius.eval_unit(env, "m"))
                {
                    let r = r.abs();
                    add_box(
                        [pa[0].min(pb[0]) - r, pa[1].min(pb[1]) - r, pa[2].min(pb[2]) - r],
                        [pa[0].max(pb[0]) + r, pa[1].max(pb[1]) + r, pa[2].max(pb[2]) + r],
                    );
                }
            }
            GeomOp::Cone { a, b, ra, rb } => {
                if let (Ok(pa), Ok(pb), Ok(ra), Ok(rb)) =
                    (eval_v3(a, env, "m"), eval_v3(b, env, "m"), ra.eval_unit(env, "m"), rb.eval_unit(env, "m"))
                {
                    let r = ra.abs().max(rb.abs());
                    add_box(
                        [pa[0].min(pb[0]) - r, pa[1].min(pb[1]) - r, pa[2].min(pb[2]) - r],
                        [pa[0].max(pb[0]) + r, pa[1].max(pb[1]) + r, pa[2].max(pb[2]) + r],
                    );
                }
            }
            GeomOp::Torus { center, major, minor, .. } => {
                if let (Ok(c), Ok(mj), Ok(mn)) =
                    (eval_v3(center, env, "m"), major.eval_unit(env, "m"), minor.eval_unit(env, "m"))
                {
                    let r = mj.abs() + mn.abs();
                    add_box([c[0] - r, c[1] - r, c[2] - r], [c[0] + r, c[1] + r, c[2] + r]);
                }
            }
            GeomOp::Ellipsoid { center, semi } => {
                if let (Ok(c), Ok(s)) = (eval_v3(center, env, "m"), eval_v3(semi, env, "m")) {
                    add_box(
                        [c[0] - s[0].abs(), c[1] - s[1].abs(), c[2] - s[2].abs()],
                        [c[0] + s[0].abs(), c[1] + s[1].abs(), c[2] + s[2].abs()],
                    );
                }
            }
            GeomOp::Rect { center, size, .. } => {
                if let (Ok(c), Ok(s)) = (eval_v2(center, env, "m"), eval_v2(size, env, "m")) {
                    add_box(
                        [c[0] - 0.5 * s[0].abs(), c[1] - 0.5 * s[1].abs(), 0.0],
                        [c[0] + 0.5 * s[0].abs(), c[1] + 0.5 * s[1].abs(), 0.0],
                    );
                }
            }
            GeomOp::Circle { center, radius } | GeomOp::RegularPolygon { center, radius, .. } => {
                if let (Ok(c), Ok(r)) = (eval_v2(center, env, "m"), radius.eval_unit(env, "m")) {
                    let r = r.abs();
                    add_box([c[0] - r, c[1] - r, 0.0], [c[0] + r, c[1] + r, 0.0]);
                }
            }
            GeomOp::Ellipse { center, semi, .. } => {
                if let (Ok(c), Ok(s)) = (eval_v2(center, env, "m"), eval_v2(semi, env, "m")) {
                    add_box([c[0] - s[0].abs(), c[1] - s[1].abs(), 0.0], [c[0] + s[0].abs(), c[1] + s[1].abs(), 0.0]);
                }
            }
            GeomOp::Polygon { pts } => {
                for p in pts {
                    if let Ok(q) = eval_v2(p, env, "m") {
                        add_box([q[0], q[1], 0.0], [q[0], q[1], 0.0]);
                    }
                }
            }
            GeomOp::Line { a, b } => {
                if let (Ok(pa), Ok(pb)) = (eval_v3(a, env, "m"), eval_v3(b, env, "m")) {
                    add_box(
                        [pa[0].min(pb[0]), pa[1].min(pb[1]), pa[2].min(pb[2])],
                        [pa[0].max(pb[0]), pa[1].max(pb[1]), pa[2].max(pb[2])],
                    );
                }
            }
            GeomOp::Polyline { pts, .. } | GeomOp::Spline { ctrl: pts, .. } => {
                for p in pts {
                    if let Ok(q) = eval_v3(p, env, "m") {
                        add_box(q, q);
                    }
                }
            }
            GeomOp::Extrude2D { dir, .. } => {
                if let Ok(d) = eval_v3(dir, env, "m") {
                    let span = d.iter().map(|x| x * x).sum::<f64>().sqrt().max(0.05);
                    add_box([-0.25, -0.25, 0.0], [0.25, 0.25, span]);
                }
            }
            _ => {}
        }
    }
    any.then_some((lo, hi))
}

fn asset_size(project: &Project, comp: &Component, env: &ParamEnv, fallback: [f64; 3]) -> [f64; 3] {
    let Some(gr) = &comp.geom else { return fallback };
    let Some(asset) = project.geometry(gr.asset_id) else { return fallback };
    if let Some((lo, hi)) = fast_asset_aabb(asset, env) {
        let sx = (hi[0] - lo[0]).max(1e-4);
        let sy = (hi[1] - lo[1]).max(1e-4);
        let sz = if asset.dim == GeomDim::D2 { 0.0 } else { (hi[2] - lo[2]).max(1e-4) };
        [sx, sy, sz]
    } else {
        fallback
    }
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

fn estimate_cfd_lbm(
    project: &Project,
    case: usize,
    env: &ParamEnv,
    host: &HostCapabilities,
) -> Option<DomainFootprint> {
    let domains: Vec<&Component> = project.components.iter().filter(|c| c.kind == "cfd_domain").collect();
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

fn estimate_fea_and_am_mag(
    project: &Project,
    case: usize,
    env: &ParamEnv,
    host: &HostCapabilities,
) -> Option<DomainFootprint> {
    let mut total_dofs: usize = 0;
    let mut total_fe_nodes: usize = 0;
    let mut total_am_nodes: usize = 0;
    let mut total_mag_2d_elems: usize = 0;
    let mut total_mag_3d_elems: usize = 0;
    let mut total_ram: u64 = 0;
    let mut total_wall = 0.0;
    let mut driver = String::new();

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
                let size = asset_size(project, c, env, [0.4, 0.2, 0.2]);
                let (h, is_tet10, is_hex20) = if let Some(gr) = &c.geom
                    && let Some(asset) = project.geometry(gr.asset_id)
                    && let Some(ms) = &asset.mesh_spec
                {
                    let lmax = size[0].max(size[1]).max(size[2]).max(1e-3);
                    let h_eff = match ms.preset {
                        Some(MeshPreset::VeryCoarse) => lmax / 10.0,
                        Some(MeshPreset::Coarse) => lmax / 16.0,
                        Some(MeshPreset::Medium) => lmax / 24.0,
                        Some(MeshPreset::Fine) => lmax / 36.0,
                        Some(MeshPreset::VeryFine) => lmax / 52.0,
                        None => ms.size.max(1e-4),
                    };
                    let shape_s = format!("{:?}", ms.shape);
                    (h_eff, shape_s.contains("10"), shape_s.contains("20"))
                } else {
                    (0.05, false, false)
                };
                let elem_choice = opt_choice(&p, "element");
                let nodes = match c.kind.as_str() {
                    "fe_solid" => {
                        let vol = (size[0] * size[1] * size[2]).max(1e-9);
                        let is_hex = elem_choice.contains("Hexa");
                        let base_elems = if is_hex { vol / (h * h * h) } else { vol / (0.118 * h * h * h) };
                        let mut n = if is_hex { base_elems } else { base_elems / 4.8 };
                        if is_tet10 || elem_choice.contains("10") {
                            n *= 4.0;
                        } else if is_hex20 || elem_choice.contains("20") {
                            n *= 3.0;
                        }
                        n.clamp(8.0, 2.0e6) as usize
                    }
                    "fe_shell" => {
                        let area = (size[0] * size[1]).max(1e-6);
                        (area / (h * h)).clamp(4.0, 5.0e5) as usize
                    }
                    _ => {
                        let len = (size[0] * size[0] + size[1] * size[1] + size[2] * size[2]).sqrt().max(0.05);
                        (len / h).clamp(2.0, 1.0e5) as usize
                    }
                };
                let scalar = opt_choice(&p, "physics").starts_with("Scalar field");
                let dpn = if c.kind == "fe_shell" {
                    6
                } else if c.kind == "fe_line" {
                    6
                } else if scalar {
                    1
                } else {
                    3
                };
                total_fe_nodes = total_fe_nodes.saturating_add(nodes);
                total_dofs = total_dofs.saturating_add(nodes * dpn);
                if driver.is_empty() {
                    driver = format!("3D/Structural FEA (~{} DOFs)", total_dofs);
                }
            }
            "weld_process" | "am_lpbf" | "am_quench" => {
                let nx = opt_int(&p, "nx").unwrap_or(16).max(2) as usize;
                let ny = opt_int(&p, "ny").unwrap_or(8).max(2) as usize;
                let nz = opt_int(&p, "nz").unwrap_or(3).max(1) as usize;
                let nodes = (nx + 1) * (ny + 1) * (nz + 1);
                total_am_nodes = total_am_nodes.saturating_add(nodes);
                total_dofs = total_dofs.saturating_add(nodes * 4);
                driver = format!("AM / Welding 3D FEM (~{nodes} nodes)");
            }
            "mag_domain_3d" | "mag_domain_2d" | "mag_domain_axi" => {
                let size = asset_size(project, c, env, [0.2, 0.2, 0.2]);
                let h = if let Some(gr) = &c.geom
                    && let Some(asset) = project.geometry(gr.asset_id)
                    && let Some(ms) = &asset.mesh_spec
                {
                    ms.size.max(1e-4)
                } else {
                    0.02
                };
                let is_3d = c.kind == "mag_domain_3d";
                let nodes = if is_3d {
                    ((size[0] * size[1] * size[2]) / (0.12 * h * h * h) / 4.8).clamp(50.0, 1.0e6) as usize
                } else {
                    ((size[0] * size[1]) / (0.43 * h * h)).clamp(20.0, 5.0e5) as usize
                };
                if is_3d {
                    total_mag_3d_elems = total_mag_3d_elems.saturating_add((nodes as f64 * 4.8) as usize);
                } else {
                    total_mag_2d_elems = total_mag_2d_elems.saturating_add(nodes.saturating_mul(2));
                }
                let dpn = if is_3d && opt_choice(&p, "solver").contains("Edge") { 3 } else { 1 };
                total_dofs = total_dofs.saturating_add(nodes * dpn);
                if driver.is_empty() {
                    driver = format!("Magnetics FEA (~{} DOFs)", nodes * dpn);
                }
            }
            kind if kind.starts_with("topopt_") => {
                let nx = opt_int(&p, "nx").unwrap_or(60).max(4) as usize;
                let ny = opt_int(&p, "ny").unwrap_or(30).max(4) as usize;
                let nz = opt_int(&p, "nz").unwrap_or(1).max(1) as usize;
                let dofs = nx * ny * nz * if nz > 1 { 3 } else { 2 };
                total_dofs = total_dofs.saturating_add(dofs);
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
    let sparse_bytes = if direct { (dofs_f.powf(4.0 / 3.0) * 260.0).min(256.0 * GIB as f64) } else { dofs_f * 4_096.0 };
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

    let has_cfd = project.components.iter().any(|c| c.kind == "cfd_domain");
    let concurrent_workers = if has_cfd || has_heavy_wbm_fe { 1 } else { n_cases.min(host.logical_cpus.max(1)) };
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
}
