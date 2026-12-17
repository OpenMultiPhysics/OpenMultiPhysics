//! GPU rasterizer of the 3D viewer (wgpu, the default eframe renderer).
//!
//! The scene is projected on the CPU ([`super::view3d::Scene`]: screen-space triangles with camera
//! depths, analytic spheres and line segments); this module rasterizes it into an offscreen,
//! multisampled target with a reversed floating-point depth buffer: triangles as perspective-
//! correct vertices, spheres as ray-traced impostors and lines as antialiased capsules, blended in
//! the same (gamma) color space as the software renderer. The resolved image is an egui texture.
//! Picking renders the components and depths of the surfaces into a second target on demand and
//! reads back the pixel under the cursor (asynchronously: the result arrives a frame later).
//!
//! Without wgpu (the glow renderer) or with `OMP_SOFTWARE_3D` set, the viewer uses its software
//! rasterizer; a GPU error switches the view to it as well.

use super::view3d::{BG_ID, Scene};
use eframe::egui::{self, Color32, Pos2};
use eframe::egui_wgpu::RenderState;
use eframe::wgpu;
use omp::render::scene::{LiquidMat, ProjectedLiquids};
use rayon::prelude::*;
use std::sync::{Arc, Mutex, OnceLock, Weak};

/// Color target: gamma-encoded 8-bit (blending in gamma space, as the software renderer), the
/// format egui samples user textures in.
const COLOR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
/// picking target: component id and camera depth (f32 bits)
const ID: wgpu::TextureFormat = wgpu::TextureFormat::Rg32Uint;
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// near distance of the reversed depth mapping depth = NEAR_Z / z (no far plane)
const NEAR_Z: f32 = 1e-5;

struct Gpu {
    rs: RenderState,
    p: Pipes,
}

/// Dedicated 2-thread Rayon pool for UI 3D vertex/instance packing and depth sorting so 60 Hz
/// rendering never contends with background physics workers on the global Rayon pool.
///
/// The cap of 2 threads is a performance tuning limit (not a core-count restriction) to avoid
/// oversubscribing interactive solver threads; it can be overridden via `OMP_UI_3D_THREADS`.
fn ui_rayon_pool() -> &'static rayon::ThreadPool {
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let threads = std::env::var("OMP_UI_3D_THREADS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(2);
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("omp-ui-3d-{i}"))
            .build()
            .expect("failed to build omp-ui-3d Rayon thread pool")
    })
}

/// Minimum primitive count before offloading GPU buffer packing / depth sorting to [`ui_rayon_pool`].
const UI_PAR_PRIM_THRESHOLD: usize = 10_000;

static GPU: OnceLock<Option<Gpu>> = OnceLock::new();

/// Sets up GPU rendering with the app's wgpu state (None: the glow renderer is in use).
pub fn init(rs: Option<&RenderState>) {
    GPU.get_or_init(|| {
        if std::env::var_os("OMP_SOFTWARE_3D").is_some() {
            return None;
        }
        let rs = rs?.clone();
        match Pipes::new(&rs) {
            Ok(p) => Some(Gpu { rs, p }),
            Err(e) => {
                eprintln!("3D view: GPU rendering unavailable ({e}); using the software renderer");
                None
            }
        }
    });
}

/// Whether the 3D views render on the GPU.
pub fn available() -> bool {
    gpu().is_some()
}

fn gpu() -> Option<&'static Gpu> {
    GPU.get().and_then(|g| g.as_ref())
}

/// Polls a future that wgpu resolves synchronously on native backends (error scopes).
fn block_on<F: std::future::Future>(f: F) -> Option<F::Output> {
    let mut f = std::pin::pin!(f);
    let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
    for _ in 0..1000 {
        if let std::task::Poll::Ready(v) = f.as_mut().poll(&mut cx) {
            return Some(v);
        }
        std::thread::yield_now();
    }
    None
}

fn bytes<T: bytemuck::Pod>(v: &[T]) -> &[u8] {
    bytemuck::cast_slice(v)
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniforms {
    /// view size (points)
    size: [f32; 2],
    /// view axis relative to the view's top-left corner (points)
    center: [f32; 2],
    /// light direction in camera coordinates
    light: [f32; 4],
    focal: f32,
    near: f32,
    /// pixels per point
    px: f32,
    /// 0.0 for perspective; > 0.0 for orthographic (`ortho_scale`, points per meter)
    ortho_scale: f32,
    /// 1.0 / max_z for linear depth in orthographic mode
    ortho_inv_far: f32,
    pad0: f32,
    pad1: f32,
    pad2: f32,
    /// studio backdrop top color (normalized sRGB)
    bg_top: [f32; 4],
    /// studio backdrop bottom color (normalized sRGB)
    bg_bot: [f32; 4],
}

/// Triangle vertex: position (points, from the view's corner), camera depth, color, component.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct TriV {
    p: [f32; 2],
    z: f32,
    c: [u8; 4],
    id: u32,
}

/// Sphere instance: center (camera coordinates) and radius, body axes, screen bounds, octant colors.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SphI {
    c: [f32; 4],
    ax: [f32; 3],
    ay: [f32; 3],
    az: [f32; 3],
    b: [f32; 4],
    c0: [u8; 4],
    c1: [u8; 4],
    id: u32,
}

/// Line segment instance: ends (points), camera depths, half width (pixels), color, pick id.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SegI {
    ab: [f32; 4],
    z: [f32; 2],
    r: f32,
    c: [u8; 4],
    id: u32,
}

/// Maximum number of distinct liquid surfaces in one frame's material uniform table.
const MAX_LIQ_MATS: usize = 32;

/// Uniform table of per-mesh liquid optical parameters (`@group(0) @binding(1)`).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct LiqMats {
    mats: [LiquidMat; MAX_LIQ_MATS],
}

impl Default for LiqMats {
    fn default() -> Self {
        Self { mats: [LiquidMat::default(); MAX_LIQ_MATS] }
    }
}

/// Translucent liquid triangle vertex (48 bytes, 16-byte aligned): screen pos, depth, camera-space pos/normal,
/// packed unorm shallow sRGB + foam, spatial depth cue, and per-mesh material index.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct LiqV {
    p: [f32; 2],
    z: f32,
    cam_p: [f32; 3],
    cam_n: [f32; 3],
    shallow_foam: [u8; 4],
    depth_cue: f32,
    mat_idx: u32,
}

/// Local-space triangle vertex of a persistent GPU-retained rigid body or terrain tile (28 bytes).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RetainedVert {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    /// Unmultiplied sRGB vertex color / shading band multiplier (`Unorm8x4`, multiplied by `BodyTransform::tint`).
    pub color: [u8; 4],
}

/// Per-body (or per-tile) GPU transform and material record uploaded each frame (176 bytes).
///
/// `model_mat` transforms local-space vertices into camera-relative world space (`world - cam.eye`),
/// preserving full `f64` translational precision even kilometers from the origin.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct BodyTransform {
    /// Column-major 4x4 local -> camera-relative world matrix.
    pub model_mat: [[f32; 4]; 4],
    /// Column-major 4x4 local -> world normal rotation matrix (upper 3x3).
    pub normal_mat: [[f32; 4]; 4],
    /// Per-body RGBA tint in `[0, 1]` (multiplies `RetainedVert::color`).
    pub tint: [f32; 4],
    /// `[metallic, roughness, use_mat (1.0 or 0.0), 0.0]`.
    pub mat_params: [f32; 4],
    /// `[pick_id, 0, 0, 0]`.
    pub meta: [u32; 4],
}

/// Camera uniform for the GPU-retained rigid-body pipeline (96 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct RetainedCam {
    /// Column-major 4x4 camera-relative world -> clip matrix (reversed-Z perspective or linear ortho).
    view_proj: [[f32; 4]; 4],
    /// Camera forward unit vector `(fx, fy, fz, 0)` for exact camera depth `z = dot(cam_f, world_rel)`.
    cam_f: [f32; 4],
    /// World-space directional light unit vector `(lx, ly, lz, 0)`.
    light_world: [f32; 4],
}

/// Persistent GPU-retained triangle mesh in local coordinates (owned by [`RetainedMeshCache`]).
#[derive(Clone)]
pub struct RetainedMesh {
    buf: Arc<wgpu::Buffer>,
    pub vert_count: u32,
    /// Bounding sphere radius in local coordinates (for fast CPU frustum culling).
    pub local_radius: f64,
}

/// One draw call in the GPU-retained pass: persistent vertex buffer + index into `RetainedFrame::transforms`.
pub struct RetainedDraw {
    pub mesh: RetainedMesh,
    pub body_idx: u32,
    /// Camera depth of the body center (used for back-to-front sorting of translucent bodies).
    pub depth: f32,
    pub translucent: bool,
}

/// Per-frame GPU-retained rigid-body & terrain payload (~1-5 KB for typical models).
#[derive(Default)]
pub struct RetainedFrame {
    pub transforms: Vec<BodyTransform>,
    pub draws: Vec<RetainedDraw>,
}

struct CachedSoilTile {
    heights: Weak<Vec<f32>>,
    ptr: usize,
    mesh: RetainedMesh,
    last_used_frame: u64,
}

/// Persistent GPU cache of static local-space rigid-body meshes and incremental terrain tiles.
///
/// Static rigid-body meshes are keyed by `(scene_gen, visual_idx)` and uploaded ONCE when the
/// `Visual` list changes (never on animation frames). Deformable soil tiles are keyed by
/// `(scene_gen, visual_idx, tile_i, tile_j)` and versioned by `Weak<Vec<f32>>` pointer identity so
/// unchanged tiles reuse their persistent GPU buffers with zero CPU triangulation or re-upload.
#[derive(Default)]
pub struct RetainedMeshCache {
    scene_gen: u64,
    meshes: HashMap<(u64, usize), RetainedMesh>,
    shared_surfs: HashMap<usize, (Weak<omp::assemble::TriSurf>, RetainedMesh)>,
    soil_tiles: HashMap<(u64, usize, i32, i32), CachedSoilTile>,
}

impl RetainedMeshCache {
    /// Advances the cache to `scene_gen`, dropping persistent buffers from previous `Visual` lists.
    pub fn set_scene_gen(&mut self, scene_gen: u64) {
        if self.scene_gen != scene_gen {
            self.scene_gen = scene_gen;
            self.meshes.clear();
            self.shared_surfs.clear();
            self.soil_tiles.clear();
        }
    }

    pub fn get(&self, scene_gen: u64, visual_idx: usize) -> Option<&RetainedMesh> {
        self.meshes.get(&(scene_gen, visual_idx))
    }

    /// Uploads `verts` into a persistent GPU vertex buffer keyed by `(scene_gen, visual_idx)`.
    pub fn insert_verts(
        &mut self,
        scene_gen: u64,
        visual_idx: usize,
        verts: &[RetainedVert],
        local_radius: f64,
    ) -> Option<RetainedMesh> {
        let g = gpu()?;
        if verts.is_empty() {
            return None;
        }
        let data = bytes(verts);
        let buf = g.rs.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("view3d retained mesh"),
            size: data.len() as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        g.rs.queue.write_buffer(&buf, 0, data);
        let mesh = RetainedMesh { buf: Arc::new(buf), vert_count: verts.len() as u32, local_radius };
        self.meshes.insert((scene_gen, visual_idx), mesh.clone());
        Some(mesh)
    }

    /// Looks up a shared `TriSurf` mesh already uploaded in this `scene_gen`, or builds and uploads it once.
    pub fn get_or_insert_surf(
        &mut self,
        scene_gen: u64,
        visual_idx: usize,
        surf: &Arc<omp::assemble::TriSurf>,
        build: impl FnOnce() -> (Vec<RetainedVert>, f64),
    ) -> Option<RetainedMesh> {
        if let Some(m) = self.meshes.get(&(scene_gen, visual_idx)) {
            return Some(m.clone());
        }
        let ptr = Arc::as_ptr(surf) as usize;
        if let Some((weak, mesh)) = self.shared_surfs.get(&ptr)
            && weak.strong_count() > 0
        {
            self.meshes.insert((scene_gen, visual_idx), mesh.clone());
            return Some(mesh.clone());
        }
        let (verts, radius) = build();
        let mesh = self.insert_verts(scene_gen, visual_idx, &verts, radius)?;
        self.shared_surfs.insert(ptr, (Arc::downgrade(surf), mesh.clone()));
        Some(mesh)
    }

    /// Incremental deformable soil tile lookup/upload. Rebuilds the tile GPU buffer ONLY when its
    /// `Arc<Vec<f32>>` height array changed since it was cached.
    pub fn get_or_update_soil_tile(
        &mut self,
        scene_gen: u64,
        visual_idx: usize,
        tile_i: i32,
        tile_j: i32,
        heights: &Arc<Vec<f32>>,
        frame_stamp: u64,
        build: impl FnOnce() -> (Vec<RetainedVert>, f64),
    ) -> Option<RetainedMesh> {
        let key = (scene_gen, visual_idx, tile_i, tile_j);
        let ptr = Arc::as_ptr(heights) as usize;
        if let Some(entry) = self.soil_tiles.get_mut(&key)
            && entry.ptr == ptr
            && entry.heights.strong_count() > 0
        {
            entry.last_used_frame = frame_stamp;
            return Some(entry.mesh.clone());
        }
        let g = gpu()?;
        let (verts, radius) = build();
        if verts.is_empty() {
            self.soil_tiles.remove(&key);
            return None;
        }
        let data = bytes(&verts);
        let buf = g.rs.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("view3d retained soil tile"),
            size: data.len() as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        g.rs.queue.write_buffer(&buf, 0, data);
        let mesh = RetainedMesh { buf: Arc::new(buf), vert_count: verts.len() as u32, local_radius: radius };
        self.soil_tiles.insert(
            key,
            CachedSoilTile { heights: Arc::downgrade(heights), ptr, mesh: mesh.clone(), last_used_frame: frame_stamp },
        );
        Some(mesh)
    }

    /// Evicts cached soil tiles not referenced in the current frame (e.g., when scrubbing backwards).
    pub fn prune_soil_tiles(&mut self, frame_stamp: u64) {
        if self.soil_tiles.len() > 64 {
            self.soil_tiles.retain(|_, v| v.last_used_frame == frame_stamp);
        }
    }
}

/// Whether the GPU-retained rigid-body pipeline is available on the active wgpu device.
pub fn retained_supported() -> bool {
    gpu().is_some_and(|g| g.p.retained.is_some())
}

const SHADER: &str = r#"
struct U {
    size: vec2<f32>,
    center: vec2<f32>,
    light: vec4<f32>,
    focal: f32,
    near: f32,
    px: f32,
    ortho_scale: f32,
    ortho_inv_far: f32,
    pad0: f32,
    pad1: f32,
    pad2: f32,
    bg_top: vec4<f32>,
    bg_bot: vec4<f32>,
};
@group(0) @binding(0) var<uniform> u: U;

struct LiqMat {
    deep_alpha: vec4<f32>,
    foam_col: vec4<f32>,
    optical: vec4<f32>,
};
struct LiqMats {
    mats: array<LiqMat, 32>,
};
@group(0) @binding(1) var<uniform> liq_mats: LiqMats;

const INV_PI: f32 = 0.318309886;

// AgX view transform (Sobotka's AgX, minimal polynomial fit of "Minimal AgX" by Benjamin Wrensch,
// MIT License, Copyright (c) 2024 Missing Deadlines (Benjamin Wrensch), see THIRD_PARTY_NOTICES.md; Rec. 2020 variant).
const AGX_SRGB_TO_2020 = mat3x3<f32>(
    vec3<f32>(0.6274039, 0.06909729, 0.01639144),
    vec3<f32>(0.32928304, 0.9195404, 0.08801331),
    vec3<f32>(0.04331307, 0.011362316, 0.89559525),
);
const AGX_2020_TO_SRGB = mat3x3<f32>(
    vec3<f32>(1.660491, -0.12455047, -0.018150763),
    vec3<f32>(-0.5876411, 1.1328999, -0.1005789),
    vec3<f32>(-0.07284986, -0.008349423, 1.1187297),
);
const AGX_INSET = mat3x3<f32>(
    vec3<f32>(0.85662715, 0.13731897, 0.11189821),
    vec3<f32>(0.09512124, 0.76124197, 0.07679942),
    vec3<f32>(0.048251606, 0.10143904, 0.8113024),
);
const AGX_OUTSET = mat3x3<f32>(
    vec3<f32>(1.1271006, -0.14132977, -0.14132977),
    vec3<f32>(-0.11060664, 1.1578237, -0.11060664),
    vec3<f32>(-0.01649394, -0.01649394, 1.2519364),
);

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let x = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = x / 12.92;
    let hi = pow((x + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, x <= vec3<f32>(0.04045));
}

fn srgb_oetf(c: vec3<f32>) -> vec3<f32> {
    let x = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = x * 12.92;
    let hi = 1.055 * pow(x, vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
    return select(hi, lo, x <= vec3<f32>(0.0031308));
}

fn agx_tonemap(lin: vec3<f32>, expo: f32) -> vec3<f32> {
    let min_ev = -12.47393;
    let max_ev = 4.026069;
    var c = AGX_INSET * (AGX_SRGB_TO_2020 * max(lin * expo, vec3<f32>(0.0)));
    c = clamp((log2(max(c, vec3<f32>(1.0e-10))) - min_ev) / (max_ev - min_ev), vec3<f32>(0.0), vec3<f32>(1.0));
    let c2 = c * c;
    let c4 = c2 * c2;
    c = 15.5 * c4 * c2 - 40.14 * c4 * c + 31.96 * c4 - 6.868 * c2 * c + 0.4298 * c2 + 0.1191 * c - vec3<f32>(0.00232);
    c = pow(max(AGX_OUTSET * c, vec3<f32>(0.0)), vec3<f32>(2.2));
    return srgb_oetf(AGX_2020_TO_SRGB * c);
}

fn eval_ggx_light(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    ndotv: f32,
    diff_albedo: vec3<f32>,
    f0: vec3<f32>,
    a2: f32,
    radiance: vec3<f32>,
) -> vec3<f32> {
    let ndotl = max(dot(n, l), 0.0);
    if (ndotl <= 0.0) {
        return vec3<f32>(0.0);
    }
    let hv = v + l;
    let h_len2 = dot(hv, hv);
    if (h_len2 < 1.0e-12) {
        return diff_albedo * INV_PI * radiance * ndotl;
    }
    let h = hv * inverseSqrt(h_len2);
    let ndoth = max(dot(n, h), 0.0);
    let vdoth = max(dot(v, h), 0.0);

    let d_denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    let d = a2 * INV_PI / max(d_denom * d_denom, 1.0e-12);

    let gv = ndotl * sqrt(ndotv * ndotv * (1.0 - a2) + a2);
    let gl = ndotv * sqrt(ndotl * ndotl * (1.0 - a2) + a2);
    let vis = 0.5 / max(gv + gl, 1.0e-5);

    let om = 1.0 - vdoth;
    let om2 = om * om;
    let f = f0 + (vec3<f32>(1.0) - f0) * (om2 * om2 * om);

    let kd = vec3<f32>(1.0) - f;
    return (kd * diff_albedo * INV_PI + d * vis * f) * radiance * ndotl;
}

fn eval_ggx_spec(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    ndotv: f32,
    f0: vec3<f32>,
    a2: f32,
    radiance: vec3<f32>,
) -> vec3<f32> {
    let ndotl = max(dot(n, l), 0.0);
    if (ndotl <= 0.0) {
        return vec3<f32>(0.0);
    }
    let hv = v + l;
    let h_len2 = dot(hv, hv);
    if (h_len2 < 1.0e-12) {
        return vec3<f32>(0.0);
    }
    let h = hv * inverseSqrt(h_len2);
    let ndoth = max(dot(n, h), 0.0);
    let vdoth = max(dot(v, h), 0.0);

    let d_denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    let d = a2 * INV_PI / max(d_denom * d_denom, 1.0e-12);

    let gv = ndotl * sqrt(ndotv * ndotv * (1.0 - a2) + a2);
    let gl = ndotv * sqrt(ndotl * ndotl * (1.0 - a2) + a2);
    let vis = 0.5 / max(gv + gl, 1.0e-5);

    let om = 1.0 - vdoth;
    let om2 = om * om;
    let f = f0 + (vec3<f32>(1.0) - f0) * (om2 * om2 * om);

    return d * vis * f * radiance * ndotl;
}

fn shade_studio_pbr(base_srgb: vec3<f32>, n_in: vec3<f32>, v: vec3<f32>, metallic: f32, roughness: f32) -> vec3<f32> {
    let albedo = srgb_to_linear(base_srgb);
    let m = clamp(metallic, 0.0, 1.0);
    let r = clamp(roughness, 0.08, 1.0);
    let a = r * r;
    let a2 = a * a;

    var n = n_in;
    if (dot(n, v) < 0.0) {
        n = -n;
    }
    let ndotv = max(dot(n, v), 1.0e-4);
    let diff_albedo = albedo * (1.0 - m);
    let f0 = mix(vec3<f32>(0.04), albedo, m);

    let l_key = u.light.xyz * inverseSqrt(max(dot(u.light.xyz, u.light.xyz), 1.0e-12));
    let l_fill = normalize(vec3<f32>(0.72, -0.12, -0.68));
    let l_rim = normalize(vec3<f32>(0.42, 0.68, 0.60));

    var lin = eval_ggx_light(n, v, l_key, ndotv, diff_albedo, f0, a2, vec3<f32>(2.15, 2.06, 1.94));
    lin += eval_ggx_light(n, v, l_fill, ndotv, diff_albedo, f0, a2, vec3<f32>(0.58, 0.65, 0.78));
    lin += eval_ggx_light(n, v, l_rim, ndotv, diff_albedo, f0, a2, vec3<f32>(0.75, 0.80, 0.90));

    let hemi_t = 0.5 * n.y + 0.5;
    let om_v = 1.0 - ndotv;
    let om_v2 = om_v * om_v;
    let f_env = f0 + (max(vec3<f32>(1.0 - r), f0) - f0) * (om_v2 * om_v2 * om_v);
    lin += (vec3<f32>(1.0) - f_env) * diff_albedo * mix(vec3<f32>(0.18, 0.17, 0.16), vec3<f32>(0.42, 0.46, 0.54), hemi_t);

    let refl = reflect(-v, n);
    let env_t = smoothstep(-0.35 - 0.55 * r, 0.45 + 0.45 * r, refl.y);
    var env_col = mix(vec3<f32>(0.14, 0.14, 0.15), vec3<f32>(0.62, 0.68, 0.78), env_t);
    let box1 = normalize(vec3<f32>(-0.28, 0.84, -0.46));
    let box2 = normalize(vec3<f32>(0.72, 0.36, -0.20));
    let lobe1 = pow(max(dot(refl, box1), 0.0), mix(22.0, 2.2, r));
    let lobe2 = pow(max(dot(refl, box2), 0.0), mix(14.0, 2.0, r));
    env_col += vec3<f32>(0.90, 0.89, 0.86) * lobe1 * mix(1.0, 0.30, r);
    env_col += vec3<f32>(0.42, 0.48, 0.58) * lobe2 * mix(1.0, 0.32, r);
    lin += env_col * f_env * mix(1.0, 0.45, r * r);

    return agx_tonemap(lin, 1.15);
}

fn ndc(p: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(p.x / u.size.x * 2.0 - 1.0, 1.0 - p.y / u.size.y * 2.0);
}

fn z_to_depth(z: f32) -> f32 {
    if (u.ortho_scale > 0.0) {
        return clamp(1.0 - z * u.ortho_inv_far, 0.0, 1.0);
    }
    return min(u.near / z, 1.0);
}

fn corner(k: u32) -> vec2<f32> {
    var c = array<vec2<f32>, 6>(vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0), vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0), vec2<f32>(0.0, 1.0));
    return c[k];
}

// ---- fullscreen vertical studio backdrop gradient (drawn before scene geometry)
struct BgOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) v: f32,
};

@vertex
fn bg_vs(@builtin(vertex_index) vi: u32) -> BgOut {
    var pos = array<vec2<f32>, 3>(vec2<f32>(-1.0, 1.0), vec2<f32>(3.0, 1.0), vec2<f32>(-1.0, -3.0));
    var uv_y = array<f32, 3>(0.0, 0.0, 2.0);
    var o: BgOut;
    o.pos = vec4<f32>(pos[vi], 0.0, 1.0);
    o.v = uv_y[vi];
    return o;
}

@fragment
fn bg_fs(i: BgOut) -> @location(0) vec4<f32> {
    let t = clamp(i.v, 0.0, 1.0);
    return vec4<f32>(mix(u.bg_top.rgb, u.bg_bot.rgb, t), 1.0);
}

// ---- triangles: clip w = camera depth (perspective-correct), depth = near / z (reversed), or linear in ortho
struct TriOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) z: f32,
    @location(2) @interpolate(flat) id: u32,
};

@vertex
fn tri_vs(@location(0) p: vec2<f32>, @location(1) z: f32, @location(2) color: vec4<f32>, @location(3) id: u32) -> TriOut {
    var o: TriOut;
    if (u.ortho_scale > 0.0) {
        o.pos = vec4<f32>(ndc(p), z_to_depth(z), 1.0);
    } else {
        o.pos = vec4<f32>(ndc(p) * z, u.near, z);
    }
    o.color = color;
    o.z = z;
    o.id = id;
    return o;
}

@fragment
fn tri_fs(i: TriOut) -> @location(0) vec4<f32> {
    return vec4<f32>(i.color.rgb, 1.0);
}

// translucent surfaces (slices): alpha-blended over the opaque ones, no depth write
@fragment
fn tri_a_fs(i: TriOut) -> @location(0) vec4<f32> {
    return vec4<f32>(i.color.rgb, i.color.a);
}

@fragment
fn tri_id_fs(i: TriOut) -> @location(0) vec2<u32> {
    return vec2<u32>(i.id, bitcast<u32>(i.z));
}

// ---- spheres: screen-space quads, ray-traced per pixel
struct SphOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) ray: vec2<f32>,
    @location(1) @interpolate(flat) c: vec4<f32>,
    @location(2) @interpolate(flat) ax: vec3<f32>,
    @location(3) @interpolate(flat) ay: vec3<f32>,
    @location(4) @interpolate(flat) az: vec3<f32>,
    @location(5) @interpolate(flat) col0: vec3<f32>,
    @location(6) @interpolate(flat) col1: vec3<f32>,
    @location(7) @interpolate(flat) id: u32,
};

@vertex
fn sph_vs(@builtin(vertex_index) vi: u32, @location(0) c: vec4<f32>, @location(1) ax: vec3<f32>, @location(2) ay: vec3<f32>, @location(3) az: vec3<f32>, @location(4) b: vec4<f32>, @location(5) col0: vec4<f32>, @location(6) col1: vec4<f32>, @location(7) id: u32) -> SphOut {
    var o: SphOut;
    let m = vec2<f32>(1.0 / u.px);
    let p = mix(b.xy - m, b.zw + m, corner(vi));
    o.pos = vec4<f32>(ndc(p), 0.0, 1.0);
    if (u.ortho_scale > 0.0) {
        o.ray = vec2<f32>((p.x - u.center.x) / u.ortho_scale, (u.center.y - p.y) / u.ortho_scale);
    } else {
        o.ray = vec2<f32>((p.x - u.center.x) / u.focal, (u.center.y - p.y) / u.focal);
    }
    o.c = c;
    o.ax = ax;
    o.ay = ay;
    o.az = az;
    o.col0 = col0.rgb;
    o.col1 = col1.rgb;
    o.id = id;
    return o;
}

// nearest hit of the view ray (x, y, 1) or parallel ray (x, y, z) in ortho: vector from center (xyz) and depth (w; <= 0: miss)
fn sph_hit(ray: vec2<f32>, c: vec4<f32>) -> vec4<f32> {
    if (u.ortho_scale > 0.0) {
        let dx = ray.x - c.x;
        let dy = ray.y - c.y;
        let h = c.w * c.w - (dx * dx + dy * dy);
        if (h < 0.0) {
            return vec4<f32>(0.0, 0.0, 0.0, -1.0);
        }
        let dt = sqrt(h);
        return vec4<f32>(dx, dy, -dt, c.z - dt);
    }
    let x = ray.x;
    let y = ray.y;
    let a = x * x + y * y + 1.0;
    let k = (x * c.x + y * c.y + c.z) / a;
    let o = vec3<f32>(k * x - c.x, k * y - c.y, k - c.z);
    let h = c.w * c.w - dot(o, o);
    if (h < 0.0) {
        return vec4<f32>(0.0, 0.0, 0.0, -1.0);
    }
    let dt = sqrt(h / a);
    return vec4<f32>(o - dt * vec3<f32>(x, y, 1.0), k - dt);
}

struct SphFrag {
    @builtin(frag_depth) depth: f32,
    @location(0) color: vec4<f32>,
};

@fragment
fn sph_fs(i: SphOut) -> SphFrag {
    let h = sph_hit(i.ray, i.c);
    if (h.w <= 0.0) {
        discard;
    }
    let n_raw = h.xyz;
    let odd = ((dot(n_raw, i.ax) < 0.0) != (dot(n_raw, i.ay) < 0.0)) != (dot(n_raw, i.az) < 0.0);
    let n = n_raw * inverseSqrt(max(dot(n_raw, n_raw), 1.0e-12));
    let rv = vec3<f32>(i.ray.x, i.ray.y, 1.0);
    let v = select(-rv * inverseSqrt(dot(rv, rv)), vec3<f32>(0.0, 0.0, -1.0), u.ortho_scale > 0.0);
    // Particle spheres (unpickable, id == u32::MAX) use a low glossy roughness for crisp wet droplet highlights
    let rough = select(0.42, 0.14, i.id == 0xFFFFFFFFu);
    var o: SphFrag;
    o.color = vec4<f32>(shade_studio_pbr(select(i.col0, i.col1, odd), n, v, 0.0, rough), 1.0);
    o.depth = z_to_depth(h.w);
    return o;
}

struct SphIdFrag {
    @builtin(frag_depth) depth: f32,
    @location(0) id: vec2<u32>,
};

@fragment
fn sph_id_fs(i: SphOut) -> SphIdFrag {
    let h = sph_hit(i.ray, i.c);
    if (h.w <= 0.0) {
        discard;
    }
    var o: SphIdFrag;
    o.id = vec2<u32>(i.id, bitcast<u32>(h.w));
    o.depth = z_to_depth(h.w);
    return o;
}

// ---- line segments: capsules with antialiased edges, depth-tested (biased towards the camera)
struct SegOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) p: vec2<f32>,
    @location(1) @interpolate(flat) ab: vec4<f32>,
    @location(2) @interpolate(flat) iz: vec2<f32>,
    @location(3) @interpolate(flat) r: f32,
    @location(4) @interpolate(flat) color: vec4<f32>,
    @location(5) @interpolate(flat) id: u32,
};

fn seg_vertex(vi: u32, ab: vec4<f32>, z: vec2<f32>, r_in: f32, color: vec4<f32>, id: u32) -> SegOut {
    var o: SegOut;
    let a = ab.xy * u.px;
    let b = ab.zw * u.px;
    let d = b - a;
    let l = length(d);
    var e = vec2<f32>(1.0, 0.0);
    if (l > 1e-4) {
        e = d / l;
    }
    let nrm = vec2<f32>(-e.y, e.x);
    let rr = r_in + 1.0;
    let uv = corner(vi);
    let p = mix(a - e * rr, b + e * rr, uv.x) + nrm * ((uv.y * 2.0 - 1.0) * rr);
    o.pos = vec4<f32>(ndc(p / u.px), 0.0, 1.0);
    o.p = p;
    o.ab = vec4<f32>(a, b);
    if (u.ortho_scale > 0.0) {
        o.iz = z;
    } else {
        o.iz = vec2<f32>(1.0 / z.x, 1.0 / z.y);
    }
    o.r = r_in;
    o.color = color;
    o.id = id;
    return o;
}

@vertex
fn seg_vs(@builtin(vertex_index) vi: u32, @location(0) ab: vec4<f32>, @location(1) z: vec2<f32>, @location(2) r: f32, @location(3) color: vec4<f32>, @location(4) id: u32) -> SegOut {
    return seg_vertex(vi, ab, z, r, color, id);
}

@vertex
fn seg_id_vs(@builtin(vertex_index) vi: u32, @location(0) ab: vec4<f32>, @location(1) z: vec2<f32>, @location(2) r: f32, @location(3) color: vec4<f32>, @location(4) id: u32) -> SegOut {
    return seg_vertex(vi, ab, z, r + 2.5 * u.px, color, id);
}

struct SegFrag {
    @builtin(frag_depth) depth: f32,
    @location(0) color: vec4<f32>,
};

@fragment
fn seg_fs(i: SegOut) -> SegFrag {
    let a = i.ab.xy;
    let d = i.ab.zw - a;
    let l2 = dot(d, d);
    var t = 0.0;
    if (l2 > 1e-6) {
        t = clamp(dot(i.p - a, d) / l2, 0.0, 1.0);
    }
    let q = i.p - (a + d * t);
    let cov = clamp(i.r + 0.5 - length(q), 0.0, 1.0);
    if (cov <= 0.0) {
        discard;
    }
    var o: SegFrag;
    if (u.ortho_scale > 0.0) {
        let z = mix(i.iz.x, i.iz.y, t);
        o.depth = clamp(z_to_depth(z) * 1.002, 0.0, 1.0);
    } else {
        o.depth = min(u.near * mix(i.iz.x, i.iz.y, t) * 1.002, 1.0);
    }
    o.color = vec4<f32>(i.color.rgb, i.color.a * cov);
    return o;
}

@fragment
fn seg_id_fs(i: SegOut) -> SphIdFrag {
    if (i.id == 0xFFFFFFFFu) {
        discard;
    }
    let a = i.ab.xy;
    let d = i.ab.zw - a;
    let l2 = dot(d, d);
    var t = 0.0;
    if (l2 > 1e-6) {
        t = clamp(dot(i.p - a, d) / l2, 0.0, 1.0);
    }
    let q = i.p - (a + d * t);
    let cov = clamp(i.r + 0.5 - length(q), 0.0, 1.0);
    if (cov <= 0.0) {
        discard;
    }
    var o: SphIdFrag;
    let z = select(1.0 / max(mix(i.iz.x, i.iz.y, t), 1e-9), mix(i.iz.x, i.iz.y, t), u.ortho_scale > 0.0);
    o.id = vec2<u32>(i.id, bitcast<u32>(z));
    if (u.ortho_scale > 0.0) {
        o.depth = clamp(z_to_depth(z) * 1.003, 0.0, 1.0);
    } else {
        o.depth = min(u.near * mix(i.iz.x, i.iz.y, t) * 1.003, 1.0);
    }
    return o;
}

// ---- translucent liquids: per-pixel Fresnel, Beer-Lambert depth tint, GGX specular, studio reflections, whitewater foam
struct LiqOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) cam_p: vec3<f32>,
    @location(1) cam_n: vec3<f32>,
    @location(2) shallow_foam: vec4<f32>,
    @location(3) depth_cue: f32,
    @location(4) @interpolate(flat) mat_idx: u32,
};

@vertex
fn liquid_vs(
    @location(0) p: vec2<f32>,
    @location(1) z: f32,
    @location(2) cam_p: vec3<f32>,
    @location(3) cam_n: vec3<f32>,
    @location(4) shallow_foam: vec4<f32>,
    @location(5) depth_cue: f32,
    @location(6) mat_idx: u32,
) -> LiqOut {
    var o: LiqOut;
    if (u.ortho_scale > 0.0) {
        o.pos = vec4<f32>(ndc(p), z_to_depth(z), 1.0);
    } else {
        o.pos = vec4<f32>(ndc(p) * z, u.near, z);
    }
    o.cam_p = cam_p;
    o.cam_n = cam_n;
    o.shallow_foam = shallow_foam;
    o.depth_cue = depth_cue;
    o.mat_idx = mat_idx;
    return o;
}

@fragment
fn liquid_fs(i: LiqOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    let mat = liq_mats.mats[min(i.mat_idx, 31u)];
    let v = select(
        -i.cam_p * inverseSqrt(max(dot(i.cam_p, i.cam_p), 1.0e-12)),
        vec3<f32>(0.0, 0.0, -1.0),
        u.ortho_scale > 0.0,
    );
    var n = i.cam_n * inverseSqrt(max(dot(i.cam_n, i.cam_n), 1.0e-12));
    let back_face = !is_front;
    if (back_face) {
        n = -n;
    } else if (dot(n, v) < 0.0) {
        // Keep grazing interpolated front-face normals facing the camera without flipping to back-face shading
        n = normalize(n - v * (dot(n, v) - 0.02));
    }
    let ndotv = clamp(abs(dot(n, v)), 1.0e-4, 1.0);

    let ior = max(mat.optical.x, 1.02);
    let base_rough = clamp(mat.optical.y, 0.03, 0.95);
    let metallic = clamp(mat.optical.z, 0.0, 1.0);
    let foam_str = clamp(mat.optical.w, 0.0, 1.0);
    let foam = clamp(i.shallow_foam.w * foam_str, 0.0, 1.0);
    let field_blend = clamp(mat.foam_col.w, 0.0, 1.0);

    let base_a = clamp(mat.deep_alpha.w, 0.05, 0.98);
    if (back_face && metallic > 0.85) {
        discard;
    }

    // Physical Schlick Fresnel from IOR (dielectrics) or metallic F0 (liquid metal)
    let r0_s = (ior - 1.0) / (ior + 1.0);
    let f0_diel = r0_s * r0_s;
    let shallow_lin = srgb_to_linear(i.shallow_foam.rgb);
    let deep_base_lin = srgb_to_linear(mat.deep_alpha.rgb);
    let deep_lin = mix(deep_base_lin, shallow_lin * 0.45, field_blend);
    let foam_lin = srgb_to_linear(mat.foam_col.rgb);

    let f0 = mix(vec3<f32>(f0_diel), shallow_lin, metallic);
    let om = 1.0 - ndotv;
    let om2 = om * om;
    let om5 = om2 * om2 * om;
    let fresnel_vec = f0 + (vec3<f32>(1.0) - f0) * om5;
    let fresnel = clamp(f0_diel + (1.0 - f0_diel) * om5, 0.0, 1.0);

    // Beer-Lambert depth cue blending view angle with liquid thickness/elevation so shallow puddles stay clear
    let view_depth = pow(ndotv, 0.72);
    let dc = clamp(i.depth_cue, 0.0, 1.0);
    let depth_t = clamp(mix(dc * 0.55, view_depth * (0.35 + 0.65 * dc), 0.75), 0.0, 1.0);
    let body_col = mix(shallow_lin, deep_lin, depth_t * (1.0 - 0.65 * foam));

    let r_eff = mix(base_rough, 0.58, foam);
    let a = max(r_eff * r_eff, 0.0025);
    let a2 = a * a;
    let diff_albedo = mix(body_col * (1.0 - metallic), foam_lin, foam);

    let l_key = u.light.xyz * inverseSqrt(max(dot(u.light.xyz, u.light.xyz), 1.0e-12));
    let l_fill = normalize(vec3<f32>(0.72, -0.12, -0.68));
    let l_rim = normalize(vec3<f32>(0.42, 0.68, 0.60));

    // Transmitted body illumination + thin-crest subsurface scatter
    let wrap_key = clamp((dot(n, l_key) + 0.45) / 1.45, 0.0, 1.0);
    let sss_back = pow(clamp(dot(-l_key, v), 0.0, 1.0), 3.0) * (1.0 - ndotv) * (1.0 - metallic) * (1.0 - foam);
    let hemi_t = 0.5 * n.y + 0.5;
    let amb_env = mix(vec3<f32>(0.24, 0.28, 0.34), vec3<f32>(0.58, 0.66, 0.78), hemi_t);

    var lin = (vec3<f32>(1.0) - fresnel_vec * (1.0 - foam)) * (
        diff_albedo * (amb_env + vec3<f32>(1.35, 1.32, 1.28) * wrap_key * INV_PI)
        + shallow_lin * (0.42 * sss_back + 0.16 * (1.0 - depth_t) * (1.0 - metallic))
    );

    // Crisp GGX specular highlights & studio reflections on front faces only; suppress on interior back faces
    // so closed tanks and bottoms never show double softbox glare.
    var spec_sum = vec3<f32>(0.0);
    if (!back_face) {
        let spec_k = eval_ggx_spec(n, v, l_key, ndotv, f0, a2, vec3<f32>(2.35, 2.28, 2.18));
        let spec_f = eval_ggx_spec(n, v, l_fill, ndotv, f0, a2, vec3<f32>(0.65, 0.72, 0.85));
        let spec_r = eval_ggx_spec(n, v, l_rim, ndotv, f0, a2, vec3<f32>(0.85, 0.90, 1.00));
        spec_sum = (spec_k + spec_f + spec_r) * (1.0 - 0.82 * foam);
        lin += spec_sum;

        // Studio sky dome + bright softbox environment reflections
        let refl = reflect(-v, n);
        let horizon = exp(-abs(refl.y) * 5.0);
        let sky_t = smoothstep(-0.22 - 0.40 * r_eff, 0.42 + 0.35 * r_eff, refl.y);
        var env_col = mix(vec3<f32>(0.10, 0.14, 0.19), vec3<f32>(0.68, 0.79, 0.94), sky_t);
        env_col += vec3<f32>(0.24, 0.28, 0.34) * horizon * (1.0 - 0.5 * r_eff);
        let box1 = normalize(vec3<f32>(-0.28, 0.84, -0.46));
        let box2 = normalize(vec3<f32>(0.72, 0.36, -0.20));
        let box3 = normalize(vec3<f32>(0.15, 0.55, 0.82));
        let lobe1 = pow(max(dot(refl, box1), 0.0), mix(64.0, 3.0, r_eff));
        let lobe2 = pow(max(dot(refl, box2), 0.0), mix(36.0, 2.5, r_eff));
        let lobe3 = pow(max(dot(refl, box3), 0.0), mix(24.0, 2.5, r_eff));
        env_col += vec3<f32>(1.45, 1.44, 1.40) * lobe1 * mix(1.0, 0.25, r_eff);
        env_col += vec3<f32>(0.62, 0.72, 0.86) * lobe2 * mix(1.0, 0.28, r_eff);
        env_col += vec3<f32>(0.45, 0.52, 0.64) * lobe3 * mix(1.0, 0.28, r_eff);
        lin += env_col * fresnel_vec * (1.0 - 0.78 * foam);
    }

    // Whitewater foam fill & rim diffuse illumination
    lin += foam * foam_lin * INV_PI * (
        vec3<f32>(0.58, 0.65, 0.78) * max(dot(n, l_fill), 0.0)
        + vec3<f32>(0.75, 0.80, 0.90) * max(dot(n, l_rim), 0.0)
    );

    // Fresnel-modulated alpha: clear at normal incidence, reflective at grazing angles (never dropping below base_a),
    // opaque on foam & bright glints; attenuated dim interior tint on back faces.
    var out_alpha: f32;
    if (back_face) {
        out_alpha = clamp(base_a * 0.22 * (1.0 - metallic), 0.0, 0.35);
    } else {
        let fresnel_a = mix(base_a, max(base_a, 0.96), fresnel * 0.85);
        let alpha = clamp(mix(fresnel_a, 0.96, foam), 0.05, 0.98);
        let spec_lum = clamp(dot(spec_sum, vec3<f32>(0.2126, 0.7152, 0.0722)) * 0.45, 0.0, 0.45);
        out_alpha = clamp(alpha + spec_lum * (1.0 - alpha), 0.05, 0.98);
    }
    return vec4<f32>(agx_tonemap(lin, 1.15), out_alpha);
}
"#;

const RETAINED_SHADER: &str = r#"
struct RetainedCam {
    view_proj: mat4x4<f32>,
    cam_f: vec4<f32>,
    light_world: vec4<f32>,
};

struct BodyTransform {
    model_mat: mat4x4<f32>,
    normal_mat: mat4x4<f32>,
    tint: vec4<f32>,
    mat_params: vec4<f32>,
    body_meta: vec4<u32>,
};

@group(0) @binding(0) var<uniform> rcam: RetainedCam;
@group(0) @binding(1) var<storage, read> bodies: array<BodyTransform>;

struct RetOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) normal_w: vec3<f32>,
    @location(1) base_col: vec4<f32>,
    @location(2) @interpolate(flat) mat_params: vec4<f32>,
    @location(3) z: f32,
    @location(4) @interpolate(flat) id: u32,
};

@vertex
fn retained_vs(
    @builtin(instance_index) body_idx: u32,
    @location(0) local_pos: vec3<f32>,
    @location(1) local_n: vec3<f32>,
    @location(2) vert_col: vec4<f32>,
) -> RetOut {
    let b = bodies[body_idx];
    let world_rel = b.model_mat * vec4<f32>(local_pos, 1.0);
    let n_w = (b.normal_mat * vec4<f32>(local_n, 0.0)).xyz;
    var o: RetOut;
    o.pos = rcam.view_proj * world_rel;
    o.normal_w = n_w;
    o.base_col = vert_col * b.tint;
    o.mat_params = b.mat_params;
    o.z = dot(rcam.cam_f.xyz, world_rel.xyz);
    o.id = b.body_meta.x;
    return o;
}

// Matches omp::render::project::{shade_k, shade_mat} in gamma-encoded sRGB space.
fn shade_retained(base: vec3<f32>, n_world: vec3<f32>, mat_params: vec4<f32>) -> vec3<f32> {
    let n_len2 = dot(n_world, n_world);
    let n = select(vec3<f32>(0.0, 0.0, 1.0), n_world * inverseSqrt(n_len2), n_len2 > 1.0e-12);
    let d = abs(dot(n, rcam.light_world.xyz));
    if (mat_params.z > 0.5) {
        let m = clamp(mat_params.x, 0.0, 1.0);
        let r = clamp(mat_params.y, 0.04, 1.0);
        let gloss = max(1.0 - r, 0.0);
        let exp_val = 4.0 + 96.0 * gloss * gloss;
        let spec = (0.04 + 0.52 * pow(gloss, 1.4)) * (0.55 + 0.45 * m) * pow(max(d, 0.0), exp_val);
        let amb = 0.28 - 0.10 * m;
        let diff = (0.64 - 0.14 * m) * d + 0.12 * m * d * d;
        let k = amb + diff;
        let spec_tint = vec3<f32>(1.0 - m) + m * (vec3<f32>(0.35) + 0.65 * base);
        return clamp(base * k + vec3<f32>(spec) * spec_tint, vec3<f32>(0.0), vec3<f32>(1.0));
    }
    let d2 = d * d;
    let d4 = d2 * d2;
    let d8 = d4 * d4;
    let d24 = d8 * d8 * d8;
    let k = 0.32 + 0.6 * d + 0.12 * d24;
    return clamp(base * k, vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn retained_fs(i: RetOut) -> @location(0) vec4<f32> {
    let rgb = shade_retained(i.base_col.rgb, i.normal_w, i.mat_params);
    return vec4<f32>(rgb, 1.0);
}

@fragment
fn retained_a_fs(i: RetOut) -> @location(0) vec4<f32> {
    let rgb = shade_retained(i.base_col.rgb, i.normal_w, i.mat_params);
    return vec4<f32>(rgb, i.base_col.a);
}

@fragment
fn retained_id_fs(i: RetOut) -> @location(0) vec2<u32> {
    return vec2<u32>(i.id, bitcast<u32>(i.z));
}
"#;

struct RetainedPipes {
    layout: wgpu::BindGroupLayout,
    body: wgpu::RenderPipeline,
    body_a: wgpu::RenderPipeline,
    body_id: wgpu::RenderPipeline,
}

impl RetainedPipes {
    fn new(dev: &wgpu::Device, samples: u32) -> Option<Self> {
        if dev.limits().max_storage_buffers_per_shader_stage < 1 {
            return None;
        }
        let scope = dev.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("view3d retained"),
            source: wgpu::ShaderSource::Wgsl(RETAINED_SHADER.into()),
        });
        let layout = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("view3d retained"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pl = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("view3d retained"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let attr = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Unorm8x4];
        let vbuf = wgpu::VertexBufferLayout {
            array_stride: size_of::<RetainedVert>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &attr,
        };
        let make = |fs: &str, format: wgpu::TextureFormat, blend: Option<wgpu::BlendState>, s: u32, write: bool| {
            dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(fs),
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("retained_vs"),
                    compilation_options: Default::default(),
                    buffers: &[Some(vbuf.clone())],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH,
                    depth_write_enabled: Some(write),
                    depth_compare: Some(wgpu::CompareFunction::Greater),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState { count: s, ..Default::default() },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState { format, blend, write_mask: wgpu::ColorWrites::ALL })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let body = make("retained_fs", COLOR, None, samples, true);
        let body_a = make("retained_a_fs", COLOR, Some(wgpu::BlendState::ALPHA_BLENDING), samples, false);
        let body_id = make("retained_id_fs", ID, None, 1, true);
        if let Some(e) = block_on(scope.pop()).flatten() {
            eprintln!("3D view: retained GPU pipeline unavailable ({e}); using dynamic GPU path");
            return None;
        }
        Some(RetainedPipes { layout, body, body_a, body_id })
    }
}

struct Pipes {
    layout: wgpu::BindGroupLayout,
    samples: u32,
    bg: wgpu::RenderPipeline,
    tri: wgpu::RenderPipeline,
    tri_a: wgpu::RenderPipeline,
    tri_id: wgpu::RenderPipeline,
    sph: wgpu::RenderPipeline,
    sph_id: wgpu::RenderPipeline,
    seg: wgpu::RenderPipeline,
    seg_id: wgpu::RenderPipeline,
    liq: wgpu::RenderPipeline,
    retained: Option<RetainedPipes>,
}

impl Pipes {
    fn new(rs: &RenderState) -> Result<Self, String> {
        let dev = &rs.device;
        let ms4 = |f: wgpu::TextureFormat| rs.adapter.get_texture_format_features(f).flags.sample_count_supported(4);
        let samples = if ms4(COLOR) && ms4(DEPTH) { 4 } else { 1 };
        let scope = dev.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("view3d"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let layout = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("view3d"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pl = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("view3d"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let tri_attr = wgpu::vertex_attr_array![0 => Float32x2, 1 => Float32, 2 => Unorm8x4, 3 => Uint32];
        let sph_attr = wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x3, 2 => Float32x3, 3 => Float32x3, 4 => Float32x4, 5 => Unorm8x4, 6 => Unorm8x4, 7 => Uint32];
        let seg_attr =
            wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x2, 2 => Float32, 3 => Unorm8x4, 4 => Uint32];
        let liq_attr = wgpu::vertex_attr_array![0 => Float32x2, 1 => Float32, 2 => Float32x3, 3 => Float32x3, 4 => Unorm8x4, 5 => Float32, 6 => Uint32];
        let tri_buf = wgpu::VertexBufferLayout {
            array_stride: size_of::<TriV>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &tri_attr,
        };
        let sph_buf = wgpu::VertexBufferLayout {
            array_stride: size_of::<SphI>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &sph_attr,
        };
        let seg_buf = wgpu::VertexBufferLayout {
            array_stride: size_of::<SegI>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &seg_attr,
        };
        let liq_buf = wgpu::VertexBufferLayout {
            array_stride: size_of::<LiqV>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &liq_attr,
        };
        struct P<'b> {
            vs: &'b str,
            fs: &'b str,
            buf: &'b wgpu::VertexBufferLayout<'b>,
            format: wgpu::TextureFormat,
            blend: Option<wgpu::BlendState>,
            samples: u32,
            write: bool,
            cmp: wgpu::CompareFunction,
        }
        let make = |p: P| {
            dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(p.fs),
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some(p.vs),
                    compilation_options: Default::default(),
                    buffers: &[Some(p.buf.clone())],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH,
                    depth_write_enabled: Some(p.write),
                    depth_compare: Some(p.cmp),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState { count: p.samples, ..Default::default() },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(p.fs),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: p.format,
                        blend: p.blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        use wgpu::CompareFunction::{Greater, GreaterEqual};
        let tri = make(P {
            vs: "tri_vs",
            fs: "tri_fs",
            buf: &tri_buf,
            format: COLOR,
            blend: None,
            samples,
            write: true,
            cmp: Greater,
        });
        let tri_a = make(P {
            vs: "tri_vs",
            fs: "tri_a_fs",
            buf: &tri_buf,
            format: COLOR,
            blend: Some(wgpu::BlendState::ALPHA_BLENDING),
            samples,
            write: false,
            cmp: Greater,
        });
        let tri_id = make(P {
            vs: "tri_vs",
            fs: "tri_id_fs",
            buf: &tri_buf,
            format: ID,
            blend: None,
            samples: 1,
            write: true,
            cmp: Greater,
        });
        let sph = make(P {
            vs: "sph_vs",
            fs: "sph_fs",
            buf: &sph_buf,
            format: COLOR,
            blend: None,
            samples,
            write: true,
            cmp: Greater,
        });
        let sph_id = make(P {
            vs: "sph_vs",
            fs: "sph_id_fs",
            buf: &sph_buf,
            format: ID,
            blend: None,
            samples: 1,
            write: true,
            cmp: Greater,
        });
        let seg = make(P {
            vs: "seg_vs",
            fs: "seg_fs",
            buf: &seg_buf,
            format: COLOR,
            blend: Some(wgpu::BlendState::ALPHA_BLENDING),
            samples,
            write: false,
            cmp: GreaterEqual,
        });
        let seg_id = make(P {
            vs: "seg_id_vs",
            fs: "seg_id_fs",
            buf: &seg_buf,
            format: ID,
            blend: None,
            samples: 1,
            write: true,
            cmp: GreaterEqual,
        });
        let liq = make(P {
            vs: "liquid_vs",
            fs: "liquid_fs",
            buf: &liq_buf,
            format: COLOR,
            blend: Some(wgpu::BlendState::ALPHA_BLENDING),
            samples,
            write: false,
            cmp: GreaterEqual,
        });
        let bg = dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("bg_fs"),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("bg_vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState { count: samples, ..Default::default() },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("bg_fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: COLOR,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        if let Some(e) = block_on(scope.pop()).flatten() {
            return Err(e.to_string());
        }
        let retained = RetainedPipes::new(dev, samples);
        Ok(Pipes { layout, samples, bg, tri, tri_a, tri_id, sph, sph_id, seg, seg_id, liq, retained })
    }
}

/// A vertex / instance buffer that grows as needed.
#[derive(Default)]
struct Buf {
    buf: Option<wgpu::Buffer>,
    cap: u64,
}

impl Buf {
    fn upload(&mut self, dev: &wgpu::Device, q: &wgpu::Queue, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        let n = data.len() as u64;
        if self.buf.is_none() || self.cap < n {
            let cap = n.next_power_of_two().max(4096);
            self.buf = Some(dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some("view3d"),
                size: cap,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.cap = cap;
        }
        if let Some(b) = &self.buf {
            q.write_buffer(b, 0, data);
        }
    }
}

/// Buffers of one view.
struct Res {
    ubuf: wgpu::Buffer,
    liq_mbuf: wgpu::Buffer,
    bind: wgpu::BindGroup,
    ret_cam_buf: wgpu::Buffer,
    body_buf: Option<wgpu::Buffer>,
    body_cap: u64,
    ret_bind: Option<wgpu::BindGroup>,
    tri: Buf,
    sph: Buf,
    seg: Buf,
    liq: Buf,
    readback: wgpu::Buffer,
}

impl Res {
    fn new(g: &Gpu) -> Self {
        let dev = &g.rs.device;
        let ubuf = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("view3d uniforms"),
            size: size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let liq_mbuf = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("view3d liquid mats"),
            size: size_of::<LiqMats>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("view3d"),
            layout: &g.p.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: liq_mbuf.as_entire_binding() },
            ],
        });
        let ret_cam_buf = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("view3d retained cam"),
            size: size_of::<RetainedCam>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let readback = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("view3d pick"),
            size: 256,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Res {
            ubuf,
            liq_mbuf,
            bind,
            ret_cam_buf,
            body_buf: None,
            body_cap: 0,
            ret_bind: None,
            tri: Buf::default(),
            sph: Buf::default(),
            seg: Buf::default(),
            liq: Buf::default(),
            readback,
        }
    }

    fn upload_retained(&mut self, g: &Gpu, cam: &RetainedCam, transforms: &[BodyTransform]) {
        let Some(rp) = &g.p.retained else { return };
        if transforms.is_empty() {
            return;
        }
        let (dev, q) = (&g.rs.device, &g.rs.queue);
        q.write_buffer(&self.ret_cam_buf, 0, bytes(std::slice::from_ref(cam)));
        let data = bytes(transforms);
        let n = data.len() as u64;
        if self.body_buf.is_none() || self.body_cap < n {
            let cap = n.next_power_of_two().max((64 * size_of::<BodyTransform>()) as u64);
            let buf = dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some("view3d retained bodies"),
                size: cap,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.ret_bind = Some(dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("view3d retained"),
                layout: &rp.layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.ret_cam_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: buf.as_entire_binding() },
                ],
            }));
            self.body_buf = Some(buf);
            self.body_cap = cap;
        }
        if let Some(b) = &self.body_buf {
            q.write_buffer(b, 0, data);
        }
    }
}

/// Render targets of one view (pixel size w × h).
struct Targets {
    w: u32,
    h: u32,
    /// multisampled color (None without multisampling)
    color_ms: Option<wgpu::TextureView>,
    /// resolved color (the image egui shows)
    color: wgpu::TextureView,
    depth: wgpu::TextureView,
    id_tex: wgpu::Texture,
    id: wgpu::TextureView,
    depth1: wgpu::TextureView,
}

impl Targets {
    fn new(g: &Gpu, w: u32, h: u32) -> Self {
        let dev = &g.rs.device;
        let size = wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 };
        let tex = |label: &str,
                   format: wgpu::TextureFormat,
                   samples: u32,
                   usage: wgpu::TextureUsages,
                   view_formats: &[wgpu::TextureFormat]| {
            dev.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size,
                mip_level_count: 1,
                sample_count: samples,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats,
            })
        };
        let att = wgpu::TextureUsages::RENDER_ATTACHMENT;
        let s = g.p.samples;
        let color = tex("view3d color", COLOR, 1, att | wgpu::TextureUsages::TEXTURE_BINDING, &[])
            .create_view(&Default::default());
        let color_ms = (s > 1).then(|| tex("view3d color ms", COLOR, s, att, &[]).create_view(&Default::default()));
        let depth = tex("view3d depth", DEPTH, s, att, &[]).create_view(&Default::default());
        let id_tex = tex("view3d pick", ID, 1, att | wgpu::TextureUsages::COPY_SRC, &[]);
        let id = id_tex.create_view(&Default::default());
        let depth1 = tex("view3d pick depth", DEPTH, 1, att, &[]).create_view(&Default::default());
        Targets { w, h, color_ms, color, depth, id_tex, id, depth1 }
    }
}

#[derive(Clone, Copy, Default)]
enum PickState {
    #[default]
    Idle,
    /// read-back requested
    Pending,
    /// read-back done, the buffer is mapped
    Mapped(u32, u32, u64),
    Failed,
}

/// GPU state of one 3D view.
#[derive(Default)]
pub struct GpuView {
    t: Option<Targets>,
    res: Option<Res>,
    tex_id: Option<egui::TextureId>,
    /// vertices of triangles, spheres, segments uploaded
    counts: [u32; 3],
    /// vertices of the translucent triangles (stored after the opaque ones)
    n_blend: u32,
    /// vertices of the translucent liquid triangles
    n_liq: u32,
    /// opaque GPU-retained draws from the last render, kept for lazy picking (`id_pass`)
    retained_opaque: Vec<(Arc<wgpu::Buffer>, u32, u32)>,
    /// the picking target is older than the image
    id_dirty: bool,
    /// render generation (picks of older images are stale)
    generation: u64,
    pick: Arc<Mutex<PickState>>,
    /// last picked pixel: x, y, generation, component, depth
    last: Option<(u32, u32, u64, u32, f32)>,
}

impl Drop for GpuView {
    fn drop(&mut self) {
        if let (Some(g), Some(id)) = (gpu(), self.tex_id) {
            g.rs.renderer.write().free_texture(&id);
        }
    }
}

fn draw(pass: &mut wgpu::RenderPass<'_>, pipe: &wgpu::RenderPipeline, buf: &Buf, n: u32, instanced: bool) {
    let Some(b) = &buf.buf else { return };
    if n == 0 {
        return;
    }
    pass.set_pipeline(pipe);
    pass.set_vertex_buffer(0, b.slice(..));
    if instanced {
        pass.draw(0..6, 0..n);
    } else {
        pass.draw(0..n, 0..1);
    }
}

fn draw_retained(
    pass: &mut wgpu::RenderPass<'_>,
    pipe: &wgpu::RenderPipeline,
    bind: &wgpu::BindGroup,
    items: &[(Arc<wgpu::Buffer>, u32, u32)],
) {
    if items.is_empty() {
        return;
    }
    pass.set_pipeline(pipe);
    pass.set_bind_group(0, bind, &[]);
    let mut last_ptr: usize = 0;
    for (buf, vert_count, body_idx) in items {
        if *vert_count == 0 {
            continue;
        }
        let ptr = Arc::as_ptr(buf) as usize;
        if ptr != last_ptr {
            pass.set_vertex_buffer(0, buf.slice(..));
            last_ptr = ptr;
        }
        pass.draw(0..*vert_count, *body_idx..(*body_idx + 1));
    }
}

/// Builds the column-major camera-relative view-projection matrix matching `tri_vs` / `z_to_depth`
/// in both reversed-Z perspective and linear orthographic modes.
fn build_retained_cam(
    cam: &omp::render::project::Cam,
    light: [f64; 3],
    origin: Pos2,
    w: u32,
    h: u32,
    px: f32,
) -> RetainedCam {
    let wf = (w as f64 / px as f64).max(1e-6);
    let hf = (h as f64 / px as f64).max(1e-6);
    let cx = (cam.c.x - origin.x) as f64;
    let cy = (cam.c.y - origin.y) as f64;
    let ax = 2.0 / wf;
    let bx = 2.0 * cx / wf - 1.0;
    let ay = 2.0 / hf;
    let by = 1.0 - 2.0 * cy / hf;
    let (r, u, f) = (cam.r, cam.u, cam.f);
    let view_proj = if cam.ortho {
        let s = cam.ortho_scale;
        let inv_far = cam.ortho_inv_far;
        [
            [(ax * s * r[0]) as f32, (ay * s * u[0]) as f32, (-inv_far * f[0]) as f32, 0.0],
            [(ax * s * r[1]) as f32, (ay * s * u[1]) as f32, (-inv_far * f[1]) as f32, 0.0],
            [(ax * s * r[2]) as f32, (ay * s * u[2]) as f32, (-inv_far * f[2]) as f32, 0.0],
            [bx as f32, by as f32, 1.0, 1.0],
        ]
    } else {
        let fl = cam.focal;
        [
            [(ax * fl * r[0] + bx * f[0]) as f32, (ay * fl * u[0] + by * f[0]) as f32, 0.0, f[0] as f32],
            [(ax * fl * r[1] + bx * f[1]) as f32, (ay * fl * u[1] + by * f[1]) as f32, 0.0, f[1] as f32],
            [(ax * fl * r[2] + bx * f[2]) as f32, (ay * fl * u[2] + by * f[2]) as f32, 0.0, f[2] as f32],
            [0.0, 0.0, NEAR_Z, 0.0],
        ]
    };
    let ll = (light[0] * light[0] + light[1] * light[1] + light[2] * light[2]).sqrt().max(1e-12);
    RetainedCam {
        view_proj,
        cam_f: [f[0] as f32, f[1] as f32, f[2] as f32, 0.0],
        light_world: [(light[0] / ll) as f32, (light[1] / ll) as f32, (light[2] / ll) as f32, 0.0],
    }
}

/// Renders the components and depths of the surfaces into the picking target.
fn id_pass(
    enc: &mut wgpu::CommandEncoder,
    g: &Gpu,
    t: &Targets,
    res: &Res,
    counts: [u32; 3],
    retained_opaque: &[(Arc<wgpu::Buffer>, u32, u32)],
) {
    let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("view3d pick"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: &t.id,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color { r: BG_ID as f64, g: 0.0, b: 0.0, a: 0.0 }),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: &t.depth1,
            depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Discard }),
            stencil_ops: None,
        }),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    if let (Some(rp), Some(ret_bind)) = (&g.p.retained, &res.ret_bind)
        && !retained_opaque.is_empty()
    {
        draw_retained(&mut pass, &rp.body_id, ret_bind, retained_opaque);
    }
    pass.set_bind_group(0, &res.bind, &[]);
    draw(&mut pass, &g.p.tri_id, &res.tri, counts[0], false);
    draw(&mut pass, &g.p.sph_id, &res.sph, counts[1], true);
    draw(&mut pass, &g.p.seg_id, &res.seg, counts[2], true);
}

impl GpuView {
    /// Renders `sc`, optional GPU-retained rigid bodies (`retained`), and translucent `liquids`
    /// (view corner `origin`, w × h pixels, `px` pixels per point); returns the egui texture of the image.
    pub fn render(
        &mut self,
        sc: &Scene,
        retained: Option<&RetainedFrame>,
        liquids: &ProjectedLiquids,
        origin: Pos2,
        w: u32,
        h: u32,
        px: f32,
        bg_top: Color32,
        bg_bot: Color32,
    ) -> Result<egui::TextureId, String> {
        let g = gpu().ok_or("no GPU")?;
        let (dev, q) = (&g.rs.device, &g.rs.queue);
        let lim = dev.limits().max_texture_dimension_2d;
        let (w, h) = (w.clamp(1, lim), h.clamp(1, lim));
        let scope = dev.push_error_scope(wgpu::ErrorFilter::Validation);
        let res = self.res.get_or_insert_with(|| Res::new(g));
        if self.t.as_ref().is_none_or(|t| t.w != w || t.h != h) {
            let t = Targets::new(g, w, h);
            let mut r = g.rs.renderer.write();
            match self.tex_id {
                Some(id) => r.update_egui_texture_from_wgpu_texture(dev, &t.color, wgpu::FilterMode::Linear, id),
                None => self.tex_id = Some(r.register_native_texture(dev, &t.color, wgpu::FilterMode::Linear)),
            }
            self.t = Some(t);
        }

        // vertex and instance data, relative to the view's corner
        let o = origin;
        let make_tri_v = |t: &omp::render::project::Tri, blend: bool| -> [TriV; 3] {
            [0, 1, 2].map(|k| {
                let [r, g, b, a] = t.colors[k].to_srgba_unmultiplied();
                TriV {
                    p: [t.p[k].x - o.x, t.p[k].y - o.y],
                    z: t.d[k].max(1e-6),
                    c: [r, g, b, if blend { a } else { 255 }],
                    id: t.comp,
                }
            })
        };
        let rgb = |c: [f32; 3]| {
            [c[0].clamp(0.0, 255.0) as u8, c[1].clamp(0.0, 255.0) as u8, c[2].clamp(0.0, 255.0) as u8, 255]
        };
        let make_sph = |s: &omp::render::project::Sphere| SphI {
            c: [s.c[0], s.c[1], s.c[2], s.r],
            ax: s.axes[0],
            ay: s.axes[1],
            az: s.axes[2],
            b: [s.bounds.min.x - o.x, s.bounds.min.y - o.y, s.bounds.max.x - o.x, s.bounds.max.y - o.y],
            c0: rgb(s.colors[0]),
            c1: rgb(s.colors[1]),
            id: s.comp,
        };
        let make_seg = |s: &omp::render::project::Seg| SegI {
            ab: [s.a.x - o.x, s.a.y - o.y, s.b.x - o.x, s.b.y - o.y],
            z: [s.za.max(1e-6), s.zb.max(1e-6)],
            r: (s.r * px).max(0.5),
            c: s.rgba,
            id: s.id,
        };
        let make_liq = |idx: u32| -> [LiqV; 3] {
            let t = &liquids.tris[idx as usize];
            let mat_idx = t.mat_idx.min((MAX_LIQ_MATS - 1) as u32);
            [0, 1, 2].map(|k| LiqV {
                p: [t.p[k].x - o.x, t.p[k].y - o.y],
                z: t.d[k].max(1e-6),
                cam_p: t.cam_p[k],
                cam_n: t.cam_n[k],
                shallow_foam: t.shallow_foam[k],
                depth_cue: t.depth_cue[k],
                mat_idx,
            })
        };

        let total_prims = sc.tris.len() + sc.spheres.len() + sc.segs.len() + liquids.tris.len();
        let (tris, n_opaque, blend_keys, blended_len, sph, seg, liq_keys, liq_tris) =
            if total_prims >= UI_PAR_PRIM_THRESHOLD {
                ui_rayon_pool().install(|| {
                    let mut tris: Vec<TriV> =
                        sc.tris.par_iter().filter(|t| !t.blend).flat_map_iter(|t| make_tri_v(t, false)).collect();
                    let n_opaque = tris.len();
                    let mut blend_keys: Vec<(u32, usize)> = sc
                        .tris
                        .par_iter()
                        .enumerate()
                        .filter(|(_, t)| t.blend)
                        .map(|(i, t)| {
                            let sum = t.d[0].max(1e-6) + t.d[1].max(1e-6) + t.d[2].max(1e-6);
                            (!sum.to_bits(), i)
                        })
                        .collect();
                    blend_keys.par_sort_unstable_by_key(|&(k, _)| k);
                    let blended_verts: Vec<TriV> =
                        blend_keys.par_iter().flat_map_iter(|&(_, i)| make_tri_v(&sc.tris[i], true)).collect();
                    let blended_len = blended_verts.len();
                    tris.extend(blended_verts);
                    let sph: Vec<SphI> = sc.spheres.par_iter().map(&make_sph).collect();
                    let seg: Vec<SegI> = sc.segs.par_iter().map(&make_seg).collect();
                    let mut liq_keys: Vec<(u32, u32)> = liquids
                        .tris
                        .par_iter()
                        .enumerate()
                        .map(|(i, t)| {
                            let sum = t.d[0].max(1e-6) + t.d[1].max(1e-6) + t.d[2].max(1e-6);
                            (!sum.to_bits(), i as u32)
                        })
                        .collect();
                    liq_keys.par_sort_unstable_by_key(|&(k, _)| k);
                    let liq_tris: Vec<[LiqV; 3]> = liq_keys.par_iter().map(|&(_, idx)| make_liq(idx)).collect();
                    (tris, n_opaque, blend_keys, blended_len, sph, seg, liq_keys, liq_tris)
                })
            } else {
                let mut tris: Vec<TriV> = Vec::with_capacity(sc.tris.len() * 3);
                let mut blend_keys: Vec<(u32, usize)> = Vec::new();
                for (i, t) in sc.tris.iter().enumerate() {
                    if !t.blend {
                        tris.extend_from_slice(&make_tri_v(t, false));
                    } else {
                        let sum = t.d[0].max(1e-6) + t.d[1].max(1e-6) + t.d[2].max(1e-6);
                        blend_keys.push((!sum.to_bits(), i));
                    }
                }
                let n_opaque = tris.len();
                blend_keys.sort_unstable_by_key(|&(k, _)| k);
                let blended_len = blend_keys.len() * 3;
                for &(_, i) in &blend_keys {
                    tris.extend_from_slice(&make_tri_v(&sc.tris[i], true));
                }
                let sph: Vec<SphI> = sc.spheres.iter().map(&make_sph).collect();
                let seg: Vec<SegI> = sc.segs.iter().map(&make_seg).collect();
                let mut liq_keys: Vec<(u32, u32)> = liquids
                    .tris
                    .iter()
                    .enumerate()
                    .map(|(i, t)| {
                        let sum = t.d[0].max(1e-6) + t.d[1].max(1e-6) + t.d[2].max(1e-6);
                        (!sum.to_bits(), i as u32)
                    })
                    .collect();
                liq_keys.sort_unstable_by_key(|&(k, _)| k);
                let liq_tris: Vec<[LiqV; 3]> = liq_keys.iter().map(|&(_, idx)| make_liq(idx)).collect();
                (tris, n_opaque, blend_keys, blended_len, sph, seg, liq_keys, liq_tris)
            };
        self.n_blend = blended_len as u32;
        self.n_liq = (liq_tris.len() * 3) as u32;
        if !liquids.mats.is_empty() {
            let mut lm = LiqMats::default();
            let nm = liquids.mats.len().min(MAX_LIQ_MATS);
            lm.mats[..nm].copy_from_slice(&liquids.mats[..nm]);
            q.write_buffer(&res.liq_mbuf, 0, bytes(std::slice::from_ref(&lm)));
        }
        res.tri.upload(dev, q, bytes(&tris));
        res.sph.upload(dev, q, bytes(&sph));
        res.seg.upload(dev, q, bytes(&seg));
        res.liq.upload(dev, q, bytes(&liq_tris));
        self.counts = [n_opaque as u32, sph.len() as u32, seg.len() as u32];
        let cam = sc.cam;
        let light =
            [cam.r, cam.u, cam.f].map(|a| (a[0] * sc.light[0] + a[1] * sc.light[1] + a[2] * sc.light[2]) as f32);
        let ortho_scale = if cam.ortho { cam.ortho_scale as f32 } else { 0.0 };
        let ortho_inv_far = if cam.ortho { cam.ortho_inv_far as f32 } else { 0.0 };
        let un = Uniforms {
            size: [w as f32 / px, h as f32 / px],
            center: [cam.c.x - o.x, cam.c.y - o.y],
            light: [light[0], light[1], light[2], 0.0],
            focal: cam.focal as f32,
            near: NEAR_Z,
            px,
            ortho_scale,
            ortho_inv_far,
            pad0: 0.0,
            pad1: 0.0,
            pad2: 0.0,
            bg_top: [bg_top.r() as f32 / 255.0, bg_top.g() as f32 / 255.0, bg_top.b() as f32 / 255.0, 1.0],
            bg_bot: [bg_bot.r() as f32 / 255.0, bg_bot.g() as f32 / 255.0, bg_bot.b() as f32 / 255.0, 1.0],
        };
        q.write_buffer(&res.ubuf, 0, bytes(std::slice::from_ref(&un)));

        // Upload tiny per-frame BodyTransform array (~1-5 KB) for GPU-retained rigid bodies & terrain tiles
        self.retained_opaque.clear();
        let mut retained_trans_sorted: Vec<(Arc<wgpu::Buffer>, u32, u32, f32)> = Vec::new();
        if g.p.retained.is_some()
            && let Some(rf) = retained
            && !rf.draws.is_empty()
            && !rf.transforms.is_empty()
        {
            let ret_cam = build_retained_cam(cam, sc.light, origin, w, h, px);
            res.upload_retained(g, &ret_cam, &rf.transforms);
            self.retained_opaque.reserve(rf.draws.len());
            for d in &rf.draws {
                if d.translucent {
                    retained_trans_sorted.push((d.mesh.buf.clone(), d.mesh.vert_count, d.body_idx, d.depth));
                } else {
                    self.retained_opaque.push((d.mesh.buf.clone(), d.mesh.vert_count, d.body_idx));
                }
            }
            if retained_trans_sorted.len() > 1 {
                retained_trans_sorted.sort_unstable_by(|a, b| b.3.total_cmp(&a.3));
            }
        }
        let retained_trans: Vec<(Arc<wgpu::Buffer>, u32, u32)> =
            retained_trans_sorted.into_iter().map(|(b, v, i, _)| (b, v, i)).collect();

        // Interleave translucent slices (`tri_a`) and liquids (`liq`) in back-to-front depth slabs when both exist,
        // so slices in front of a liquid are not occluded behind it while capping pipeline switches at <= 64.
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum TransKind {
            Slice,
            Liq,
        }
        let mut trans_runs: Vec<(TransKind, u32, u32)> = Vec::new();
        let push_run = |runs: &mut Vec<(TransKind, u32, u32)>, kind: TransKind, start: u32, end: u32| {
            if start >= end {
                return;
            }
            if let Some(last) = runs.last_mut()
                && last.0 == kind
                && last.2 == start
            {
                last.2 = end;
            } else {
                runs.push((kind, start, end));
            }
        };
        if self.n_blend > 0 && self.n_liq > 0 {
            let z_of_key = |k: u32| f32::from_bits(!k);
            let z_hi = z_of_key(blend_keys[0].0).max(z_of_key(liq_keys[0].0));
            let z_lo = z_of_key(blend_keys[blend_keys.len() - 1].0).min(z_of_key(liq_keys[liq_keys.len() - 1].0));
            let base_b = self.counts[0];
            if z_hi <= z_lo + 1e-6 {
                push_run(&mut trans_runs, TransKind::Slice, base_b, base_b + self.n_blend);
                push_run(&mut trans_runs, TransKind::Liq, 0, self.n_liq);
            } else {
                const SLABS: usize = 32;
                let (mut bi, mut li) = (0usize, 0usize);
                for s in 0..SLABS {
                    let z_cut = if s + 1 == SLABS { 0.0 } else { z_hi - (s + 1) as f32 * (z_hi - z_lo) / SLABS as f32 };
                    let li0 = li;
                    while li < liq_keys.len() && z_of_key(liq_keys[li].0) >= z_cut {
                        li += 1;
                    }
                    let bi0 = bi;
                    while bi < blend_keys.len() && z_of_key(blend_keys[bi].0) >= z_cut {
                        bi += 1;
                    }
                    // Within one slab, draw whichever stream starts farther behind first.
                    let l_far = (li > li0).then(|| z_of_key(liq_keys[li0].0)).unwrap_or(-1.0);
                    let b_far = (bi > bi0).then(|| z_of_key(blend_keys[bi0].0)).unwrap_or(-1.0);
                    if l_far >= b_far {
                        push_run(&mut trans_runs, TransKind::Liq, (li0 * 3) as u32, (li * 3) as u32);
                        push_run(
                            &mut trans_runs,
                            TransKind::Slice,
                            base_b + (bi0 * 3) as u32,
                            base_b + (bi * 3) as u32,
                        );
                    } else {
                        push_run(
                            &mut trans_runs,
                            TransKind::Slice,
                            base_b + (bi0 * 3) as u32,
                            base_b + (bi * 3) as u32,
                        );
                        push_run(&mut trans_runs, TransKind::Liq, (li0 * 3) as u32, (li * 3) as u32);
                    }
                }
            }
        } else if self.n_blend > 0 {
            push_run(&mut trans_runs, TransKind::Slice, self.counts[0], self.counts[0] + self.n_blend);
        } else if self.n_liq > 0 {
            push_run(&mut trans_runs, TransKind::Liq, 0, self.n_liq);
        }

        let Some(t) = self.t.as_ref() else { return Err("no render target".into()) };
        let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("view3d") });
        {
            let (view, resolve) = match &t.color_ms {
                Some(ms) => (ms, Some(&t.color)),
                None => (&t.color, None),
            };
            let clear = wgpu::Color {
                r: bg_top.r() as f64 / 255.0,
                g: bg_top.g() as f64 / 255.0,
                b: bg_top.b() as f64 / 255.0,
                a: 1.0,
            };
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("view3d"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: resolve,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(clear), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &t.depth,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Discard }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if bg_top != bg_bot {
                pass.set_bind_group(0, &res.bind, &[]);
                pass.set_pipeline(&g.p.bg);
                pass.draw(0..3, 0..1);
            }
            if let (Some(rp), Some(ret_bind)) = (&g.p.retained, &res.ret_bind)
                && !self.retained_opaque.is_empty()
            {
                draw_retained(&mut pass, &rp.body, ret_bind, &self.retained_opaque);
            }
            pass.set_bind_group(0, &res.bind, &[]);
            draw(&mut pass, &g.p.tri, &res.tri, self.counts[0], false);
            draw(&mut pass, &g.p.sph, &res.sph, self.counts[1], true);
            if let (Some(rp), Some(ret_bind)) = (&g.p.retained, &res.ret_bind)
                && !retained_trans.is_empty()
            {
                draw_retained(&mut pass, &rp.body_a, ret_bind, &retained_trans);
                pass.set_bind_group(0, &res.bind, &[]);
            }
            for (kind, start, end) in trans_runs {
                match kind {
                    TransKind::Slice => {
                        if let Some(b) = &res.tri.buf {
                            pass.set_pipeline(&g.p.tri_a);
                            pass.set_vertex_buffer(0, b.slice(..));
                            pass.draw(start..end, 0..1);
                        }
                    }
                    TransKind::Liq => {
                        if let Some(b) = &res.liq.buf {
                            pass.set_pipeline(&g.p.liq);
                            pass.set_vertex_buffer(0, b.slice(..));
                            pass.draw(start..end, 0..1);
                        }
                    }
                }
            }
            draw(&mut pass, &g.p.seg, &res.seg, self.counts[2], true);
        }
        q.submit([enc.finish()]);
        self.id_dirty = true;
        self.generation += 1;
        if let Some(e) = block_on(scope.pop()).flatten() {
            return Err(e.to_string());
        }
        self.tex_id.ok_or_else(|| "no texture".into())
    }

    /// Component and camera depth of the surface at pixel (x, y), and whether the answer is
    /// current (otherwise it is the last one read back; a new read-back is under way).
    pub fn pick(&mut self, x: u32, y: u32) -> (Option<(u32, f32)>, bool) {
        let Some(g) = gpu() else { return (None, true) };
        let (Some(t), Some(res)) = (self.t.as_ref(), self.res.as_ref()) else { return (None, true) };
        let dev = &g.rs.device;
        let _ = dev.poll(wgpu::PollType::Poll);
        let st = *self.pick.lock().unwrap_or_else(|e| e.into_inner());
        match st {
            PickState::Mapped(px, py, generation) => {
                let v = res.readback.get_mapped_range(0..8).ok().map(|b| {
                    (
                        u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                        f32::from_bits(u32::from_le_bytes([b[4], b[5], b[6], b[7]])),
                    )
                });
                res.readback.unmap();
                if let Some((id, z)) = v {
                    self.last = Some((px, py, generation, id, z));
                }
                *self.pick.lock().unwrap_or_else(|e| e.into_inner()) = PickState::Idle;
            }
            PickState::Failed => *self.pick.lock().unwrap_or_else(|e| e.into_inner()) = PickState::Idle,
            _ => {}
        }
        let pending = matches!(*self.pick.lock().unwrap_or_else(|e| e.into_inner()), PickState::Pending);
        let fresh = self.last.is_some_and(|l| l.0 == x && l.1 == y && l.2 == self.generation);
        if !pending && !fresh && x < t.w && y < t.h {
            let scope = dev.push_error_scope(wgpu::ErrorFilter::Validation);
            let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("view3d pick") });
            if self.id_dirty {
                id_pass(&mut enc, g, t, res, self.counts, &self.retained_opaque);
                self.id_dirty = false;
            }
            enc.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: &t.id_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d { x, y, z: 0 },
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &res.readback,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(256),
                        rows_per_image: Some(1),
                    },
                },
                wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            );
            g.rs.queue.submit([enc.finish()]);
            let generation = self.generation;
            *self.pick.lock().unwrap_or_else(|e| e.into_inner()) = PickState::Pending;
            let st = self.pick.clone();
            res.readback.map_async(wgpu::MapMode::Read, 0..8, move |r| {
                *st.lock().unwrap_or_else(|e| e.into_inner()) =
                    if r.is_ok() { PickState::Mapped(x, y, generation) } else { PickState::Failed };
            });
            if block_on(scope.pop()).flatten().is_some() {
                *self.pick.lock().unwrap_or_else(|e| e.into_inner()) = PickState::Idle;
            }
        }
        (self.last.map(|l| (l.3, l.4)), fresh)
    }
}

// ---- live renderer (Enhanced and Path traced presets) ---------------------------------------------------------------

use eframe::egui_wgpu;
use omp::render::live::{LiveRenderer, LiveSettings, LiveStatus};
use omp::render::project::Cam as LiveCam;
use omp::render::scene::RenderScene;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

const BLIT: &str = "
@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var smp: sampler;
struct VOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex fn vs(@builtin(vertex_index) i: u32) -> VOut {
    var p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    var o: VOut;
    o.pos = vec4<f32>(p[i], 0.0, 1.0);
    o.uv = vec2<f32>((p[i].x + 1.0) * 0.5, (1.0 - p[i].y) * 0.5);
    return o;
}
@fragment fn fs(i: VOut) -> @location(0) vec4<f32> {
    return textureSample(tex, smp, i.uv);
}
";

/// Draws the image of a live renderer (premultiplied alpha) into the viewport rectangle of an egui paint callback.
struct Blit {
    layout: wgpu::BindGroupLayout,
    pipe: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
}

impl Blit {
    fn new(dev: &wgpu::Device, format: wgpu::TextureFormat) -> Result<Self, String> {
        let val_scope = dev.push_error_scope(wgpu::ErrorFilter::Validation);
        let int_scope = dev.push_error_scope(wgpu::ErrorFilter::Internal);
        let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("view3d live blit"),
            source: wgpu::ShaderSource::Wgsl(BLIT.into()),
        });
        let layout = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("view3d live blit"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let pl = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("view3d live blit"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipe = dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("view3d live blit"),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let sampler = dev.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let e_int = block_on(int_scope.pop()).flatten();
        let e_val = block_on(val_scope.pop()).flatten();
        if let Some(e) = e_val.or(e_int) {
            return Err(format!("live blit pipeline: {e}"));
        }
        Ok(Blit { layout, pipe, sampler })
    }

    fn bind(&self, dev: &wgpu::Device, view: &wgpu::TextureView) -> wgpu::BindGroup {
        dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("view3d live blit"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sampler) },
            ],
        })
    }
}

/// The live renderer of one 3D view and what the last frame left of it.
#[derive(Default)]
struct Slot {
    r: Option<LiveRenderer>,
    bind: Option<wgpu::BindGroup>,
    out_size: [u32; 2],
    tex_gen: u64,
    status: Option<LiveStatus>,
    /// scene revision that `status` reflects
    rendered_rev: Option<u64>,
    /// the renderer failed: the view draws with the raster
    error: Option<String>,
}

/// The live renderers of all views, kept in the callback resources of egui-wgpu.
#[derive(Default)]
struct LiveStore {
    slots: HashMap<u64, Slot>,
    blit: Option<Blit>,
    blit_err: Option<String>,
}

static LIVE_ID: AtomicU64 = AtomicU64::new(1);

/// Handle of the live renderer of one 3D view (created on first use, removed with the view).
pub struct LiveView {
    id: u64,
}

impl LiveView {
    pub fn new() -> Self {
        LiveView { id: LIVE_ID.fetch_add(1, Ordering::Relaxed) }
    }

    /// The paint callback of one frame: `scene` with its revision (uploaded when the revision is new), the camera, the target size
    /// in pixels and the settings.
    pub fn callback(
        &self,
        rect: egui::Rect,
        scene: Arc<RenderScene>,
        revision: u64,
        cam: LiveCam,
        w: u32,
        h: u32,
        settings: LiveSettings,
        interacting: bool,
    ) -> egui::PaintCallback {
        egui_wgpu::Callback::new_paint_callback(
            rect,
            LiveCb { id: self.id, scene, revision, cam, w, h, settings, interacting },
        )
    }

    /// Status of the renderer and its error, if any.
    pub fn status(&self) -> (Option<LiveStatus>, Option<String>) {
        let (st, err, _) = self.status_with_rev();
        (st, err)
    }

    /// Status of the renderer, its error, and the scene revision it last rendered.
    pub fn status_with_rev(&self) -> (Option<LiveStatus>, Option<String>, Option<u64>) {
        let Some(g) = gpu() else { return (None, Some("no GPU".into()), None) };
        let r = g.rs.renderer.read();
        match r.callback_resources.get::<LiveStore>().and_then(|s| s.slots.get(&self.id)) {
            Some(s) => (s.status.clone(), s.error.clone(), s.rendered_rev),
            None => (None, None, None),
        }
    }
}

impl Drop for LiveView {
    fn drop(&mut self) {
        if let Some(g) = gpu() {
            if let Some(s) = g.rs.renderer.write().callback_resources.get_mut::<LiveStore>() {
                s.slots.remove(&self.id);
            }
        }
    }
}

struct LiveCb {
    id: u64,
    scene: Arc<RenderScene>,
    revision: u64,
    cam: LiveCam,
    w: u32,
    h: u32,
    settings: LiveSettings,
    interacting: bool,
}

impl egui_wgpu::CallbackTrait for LiveCb {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _sd: &egui_wgpu::ScreenDescriptor,
        enc: &mut wgpu::CommandEncoder,
        res: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(g) = gpu() else { return vec![] };
        if res.get::<LiveStore>().is_none() {
            res.insert(LiveStore::default());
        }
        let Some(store) = res.get_mut::<LiveStore>() else { return vec![] };
        let LiveStore { slots, blit, blit_err } = store;
        let slot = slots.entry(self.id).or_default();
        if slot.error.is_some() {
            slot.bind = None;
            return vec![];
        }
        if blit.is_none() {
            if let Some(e) = blit_err.as_ref() {
                slot.bind = None;
                slot.error = Some(e.clone());
                return vec![];
            }
            match Blit::new(device, g.rs.target_format) {
                Ok(b) => *blit = Some(b),
                Err(e) => {
                    *blit_err = Some(e.clone());
                    slot.bind = None;
                    slot.error = Some(e);
                    return vec![];
                }
            }
        }
        let Some(blit) = blit.as_ref() else { return vec![] };
        if slot.r.is_none() {
            let val_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let int_scope = device.push_error_scope(wgpu::ErrorFilter::Internal);
            let created = LiveRenderer::new(&g.rs.adapter, device, queue, g.rs.target_format);
            let e_int = block_on(int_scope.pop()).flatten();
            let e_val = block_on(val_scope.pop()).flatten();
            let scope_err = e_val.or(e_int).map(|e| e.to_string());
            match (created, scope_err) {
                (Ok(r), None) => slot.r = Some(r),
                (Err(e), _) | (_, Some(e)) => {
                    slot.error = Some(e);
                    return vec![];
                }
            }
        }
        let Slot { r, bind, out_size, tex_gen, status, rendered_rev, error } = slot;
        let Some(r) = r.as_mut() else { return vec![] };
        r.set_scene_arc(&self.scene, self.revision);
        let cur_size = [self.w.max(1), self.h.max(1)];
        let val_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let int_scope = device.push_error_scope(wgpu::ErrorFilter::Internal);
        let render_err = r.render(enc, &self.cam, cur_size[0], cur_size[1], &self.settings, self.interacting).err();
        let cur_gen = r.texture_generation();
        let bind_ok = if render_err.is_none() {
            if let Some(view) = r.output_view() {
                if bind.is_none() || *out_size != cur_size || *tex_gen != cur_gen {
                    *bind = Some(blit.bind(device, view));
                    *out_size = cur_size;
                    *tex_gen = cur_gen;
                }
                true
            } else {
                false
            }
        } else {
            false
        };
        let e_int = block_on(int_scope.pop()).flatten();
        let e_val = block_on(val_scope.pop()).flatten();
        let scope_err = e_val.or(e_int).map(|e| e.to_string());
        match (render_err, scope_err) {
            (None, None) if bind_ok => {
                *rendered_rev = Some(self.revision);
            }
            (Some(e), _) | (_, Some(e)) => {
                *bind = None;
                *out_size = [0, 0];
                *tex_gen = 0;
                *error = Some(e);
            }
            _ => {}
        }
        *status = Some(r.status());
        vec![]
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        pass: &mut wgpu::RenderPass<'static>,
        res: &egui_wgpu::CallbackResources,
    ) {
        let Some(store) = res.get::<LiveStore>() else { return };
        let (Some(blit), Some(bind)) = (store.blit.as_ref(), store.slots.get(&self.id).and_then(|s| s.bind.as_ref()))
        else {
            return;
        };
        pass.set_pipeline(&blit.pipe);
        pass.set_bind_group(0, bind, &[]);
        pass.draw(0..3, 0..1);
    }
}
