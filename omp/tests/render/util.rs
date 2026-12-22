//! Helpers of the render tests: a random number generator, small vector functions, still images through the raster
//! backend, and the graphics adapter guard of the GPU tests (a test skips when there is no usable adapter).
#![allow(dead_code)]

use omp::render::export::{CameraSpec, Preset, Still, StillRequest, StillSource, render_still};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};

pub type V3 = [f64; 3];

// ------------------------------------------------------------------------------------------------ numbers

/// xorshift64* generator: the same sequence on every platform.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed.max(1))
    }
    pub fn bits(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    /// Uniform in [0, 1).
    pub fn f(&mut self) -> f64 {
        (self.bits() >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn range(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.f()
    }
    /// Uniform on the unit sphere.
    pub fn unit(&mut self) -> V3 {
        let z = self.range(-1.0, 1.0);
        let p = self.range(0.0, 2.0 * std::f64::consts::PI);
        let r = (1.0 - z * z).sqrt();
        [r * p.cos(), r * p.sin(), z]
    }
}

pub fn add3(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
pub fn sub3(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
pub fn mul3(a: V3, k: f64) -> V3 {
    [a[0] * k, a[1] * k, a[2] * k]
}
pub fn dot3(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
pub fn cross3(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
pub fn len3(a: V3) -> f64 {
    dot3(a, a).sqrt()
}
pub fn unit3(a: V3) -> V3 {
    mul3(a, 1.0 / len3(a))
}
pub fn to_f32(a: V3) -> [f32; 3] {
    [a[0] as f32, a[1] as f32, a[2] as f32]
}
pub fn to_f64(a: [f32; 3]) -> V3 {
    [a[0] as f64, a[1] as f64, a[2] as f64]
}

pub use crate::common::rel;

// ------------------------------------------------------------------------------------------------ stills

/// The initial state of the example `id` as a still source (no simulation).
pub fn preview_source(id: &str) -> StillSource {
    let src = StillSource::from_preview(id, &crate::common::demo_id(id));
    assert!(src.warnings.is_empty(), "{id}: {:?}", src.warnings);
    src
}

/// A raster still of `w` x `h` pixels, last frame, with the given camera.
pub fn raster_still(src: &StillSource, w: usize, h: usize, camera: CameraSpec) -> Still {
    let req = StillRequest { preset: Preset::Raster, width: w, height: h, camera, ..Default::default() };
    render_still(src, &req).unwrap_or_else(|e| panic!("{}: render failed: {e}", src.name))
}

/// Fraction of the pixels of an RGBA image that differ from the background color.
pub fn foreground_fraction(rgba: &[u8], bg: [u8; 4]) -> f64 {
    let n = rgba.len() / 4;
    let fg = rgba.chunks_exact(4).filter(|p| p[0] != bg[0] || p[1] != bg[1] || p[2] != bg[2]).count();
    fg as f64 / n as f64
}

/// Number of different RGB colors of an RGBA image.
pub fn distinct_colors(rgba: &[u8]) -> usize {
    rgba.chunks_exact(4).map(|p| [p[0], p[1], p[2]]).collect::<HashSet<_>>().len()
}

// ------------------------------------------------------------------------------------------------ graphics adapter

static GPU_LOCK: Mutex<()> = Mutex::new(());

/// The shared path tracer of the process, held exclusively while a GPU test runs (the tests of a binary run in
/// parallel threads; one device, one test at a time keeps the timing and the memory use predictable).
pub struct Gpu {
    pub adapter: String,
    _lock: MutexGuard<'static, ()>,
}

/// The graphics adapter, or None (after printing why) when there is none that can run the path tracer. A failure of the
/// pipelines on an adapter that exists is a test failure, not a skip. `OMP_RENDER_REQUIRE_GPU=1` turns the skip into a
/// failure.
pub fn gpu() -> Option<Gpu> {
    let lock = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    match omp::render::pt::shared() {
        Ok(pt) => Some(Gpu { adapter: pt.adapter(), _lock: lock }),
        Err(e) => {
            // no adapter, an adapter without the capabilities the renderer needs (or only a software one), or the
            // OpenGL renderer selected. A device request that fails on a suitable adapter ("cannot create the
            // graphics device") is a defect and fails the test.
            let no_device =
                ["no graphics adapter", "adapter cannot run", "OMP_RENDERER=glow"].iter().any(|k| e.contains(k));
            if !no_device || std::env::var("OMP_RENDER_REQUIRE_GPU").is_ok_and(|v| v != "0" && !v.is_empty()) {
                panic!("the path tracer is not available: {e}");
            }
            crate::common::skip_note(&format!(
                "no usable graphics adapter ({e}); set OMP_RENDER_REQUIRE_GPU=1 to fail instead of skip"
            ));
            None
        }
    }
}

/// Directory for the files of the render tests.
pub fn out_dir(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("render").join(name)
}

/// Runs the check `name` of `omp-cli render-check` in its quick form and returns its report object (None: skipped, no
/// adapter). Fails when the check itself reports an error.
pub fn gpu_check(name: &str) -> Option<Value> {
    let g = gpu()?;
    let report = omp::render::pt_check::run(name, true, &out_dir(&format!("check_{name}")))
        .unwrap_or_else(|e| panic!("render check {name}: {e}"));
    let c = report["checks"][name].clone();
    eprintln!("render check {name} on {}: {:.2} s", g.adapter, c["seconds"].as_f64().unwrap_or(f64::NAN));
    assert!(c["error"].is_null(), "render check {name} failed to run: {}", c["error"]);
    Some(c)
}

static CHECK_CACHE: Mutex<Option<HashMap<String, Option<Value>>>> = Mutex::new(None);

/// [`gpu_check`] run once per process: several tests read different parts of one check report (the `materials` check renders
/// about twenty images). The cache lock is held while the check runs, so concurrent callers wait for the one report.
pub fn gpu_check_cached(name: &str) -> Option<Value> {
    let mut cache = CHECK_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    cache.get_or_insert_with(HashMap::new).entry(name.to_string()).or_insert_with(|| gpu_check(name)).clone()
}

/// The row `name` of the `checks` list of a check report that has one (the `export` check), with its `pass` flag and detail.
pub fn check_row<'a>(report: &'a Value, name: &str) -> &'a Value {
    arr(&report["checks"])
        .iter()
        .find(|r| r["check"] == name)
        .unwrap_or_else(|| panic!("the report has no row '{name}': {report}"))
}

/// A number of a report object.
pub fn num(v: &Value) -> f64 {
    v.as_f64().unwrap_or_else(|| panic!("not a number: {v}"))
}

/// The array of a report object.
pub fn arr(v: &Value) -> &Vec<Value> {
    v.as_array().unwrap_or_else(|| panic!("not an array: {v}"))
}

// ------------------------------------------------------------------------------------------------ random primitives

use omp::render::accel::{GpuCapsule, GpuSphere, GpuTriangle};

/// `n` independent random triangles: centers uniform in [-1, 1]^3, corners up to 0.25 away from the center.
pub fn triangle_soup(rng: &mut Rng, n: usize) -> Vec<GpuTriangle> {
    (0..n)
        .map(|i| {
            let c = [rng.range(-1.0, 1.0), rng.range(-1.0, 1.0), rng.range(-1.0, 1.0)];
            let mut v = [[0f32; 3]; 3];
            for k in 0..3 {
                v[k] = to_f32(add3(c, mul3(rng.unit(), rng.range(0.03, 0.25))));
            }
            GpuTriangle { v0: v[0], i0: 3 * i as u32, v1: v[1], i1: 3 * i as u32 + 1, v2: v[2], i2: 3 * i as u32 + 2 }
        })
        .collect()
}

/// `n` random spheres of radius 0.01 to 0.1 with centers in [-1, 1]^3.
pub fn random_spheres(rng: &mut Rng, n: usize) -> Vec<GpuSphere> {
    (0..n)
        .map(|_| GpuSphere {
            center: to_f32([rng.range(-1.0, 1.0), rng.range(-1.0, 1.0), rng.range(-1.0, 1.0)]),
            radius: rng.range(0.01, 0.1) as f32,
        })
        .collect()
}

/// `n` random capsules: a segment of length up to 0.3 from a point in [-1, 1]^3, radius 0.01 to 0.05.
pub fn random_capsules(rng: &mut Rng, n: usize) -> Vec<GpuCapsule> {
    (0..n)
        .map(|_| {
            let a = [rng.range(-1.0, 1.0), rng.range(-1.0, 1.0), rng.range(-1.0, 1.0)];
            let b = add3(a, mul3(rng.unit(), rng.range(0.0, 0.3)));
            GpuCapsule { pa: to_f32(a), radius: rng.range(0.01, 0.05) as f32, pb: to_f32(b), material: 0 }
        })
        .collect()
}

// ------------------------------------------------------------------------------------------------ sequences

/// The initial state of the example `id` as a source of `n` frames at t = 0, `dt`, 2 `dt`, ... (the same snapshot repeated, so
/// that sequence exports can be tested without a simulation).
pub fn repeated_source(id: &str, n: usize, dt: f64) -> StillSource {
    let mut src = preview_source(id);
    let first = src.frames[0].clone();
    src.frames = (0..n).map(|k| omp::run::Snapshot { t: dt * k as f64, ..first.clone() }).collect();
    src
}
