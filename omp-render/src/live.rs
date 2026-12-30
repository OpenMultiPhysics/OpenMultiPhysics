//! The live renderer of the 3D view: three presets over one extracted [`RenderScene`], drawn into an offscreen
//! texture that the application's paint callback blits.
//!
//! * `Raster`: the GPU raster ([`GpuRaster`]) over a transparent background.
//! * `Enhanced`: the path tracer ([`PathTracer`]) with one or two path vertices (shadows, ambient occlusion, one bounce), a few
//!   samples per frame, and the a-trous denoiser of [`super::denoise`] on the temporally accumulated frames.
//! * `Pt`: the same with six path vertices; at rest the samples accumulate until `max_spp`.
//!
//! The renderer records into the command encoder of the caller and never waits: no readback and no poll with a wait in
//! [`LiveRenderer::render`] (the timestamps of the last frames come back through `map_async`, [`LiveRenderer::pick`] blocks for one
//! texel and is for a click or a hover). The geometry of an animated model is refitted ([`super::pt_scene::PtCpu::refit`], the T2
//! acceleration structures are rebuilt in the frame's encoder), and an adaptive controller holds the target frame time by the samples
//! per frame and the resolution of the traced image while the camera moves, and refines the image at rest.
//!
//! The device is the application's (egui-wgpu): no error or device-lost handler is installed, pipelines are created inside error
//! scopes and the first frame of a scene is traced once at 16 x 16 pixels, submitted and waited for inside error scopes, so that a
//! shader or pipeline problem is an `Err` (the view then draws with the raster) and not a panic of the uncaptured-error handler.

use super::accel::BuildQuality;
use super::denoise::{self, DenoiseFrame, DenoiseInput, DenoiseTargets, Denoiser};
use super::device::RenderDevice;
use super::env::{self, EnvSettings};
use super::export::VolumeSetting;
use super::gpu_caps::{MIN_STORAGE_BUFFERS_T1, is_dx12_fxc};
use super::project::Cam;
use super::pt::{
    ColorMode, PathTracer, PtCamera, PtLiveFrame, PtLiveTargets, PtOptions, PtScene, RefitAttempt, Tier, TierChoice,
};
use super::pt_scene::{PtGeometry, PtLighting};
use super::raster::GpuRaster;
use super::scene::RenderScene;
use super::util::{buffer_empty, with_error_scopes};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const BLIT_COMMON: &str = include_str!("shaders/enh_blit.wgsl");
const BLIT_BUF: &str = include_str!("shaders/enh_blit_buf.wgsl");
const BLIT_TEX: &str = include_str!("shaders/enh_blit_tex.wgsl");

/// Pixels the path tracer renders at most (a 1080p image): a larger window is traced smaller and the image is scaled up (the
/// buffers of the tracer and the denoiser take 224 bytes per traced pixel).
const MAX_TRACED_PX: f64 = 2.4e6;
/// Multipliers of the resolution scale the adaptive mode steps through while the camera moves.
const SCALE_STEPS: [f32; 3] = [1.0, 0.75, 0.5];
/// Starting tile edge of the live frames [px] (one dispatch per tile and sample).
const TILE: u32 = 512;
/// Frames of the running mean of a static view (antialiasing; the temporal history does the noise).
const REFINE_WINDOW: u32 = 15;

// ------------------------------------------------------------------------------------------------ settings and status

/// The three presets of the 3D view.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LivePreset {
    /// the GPU raster
    #[default]
    Raster,
    /// ray traced shadows, ambient occlusion and one bounce, denoised
    Enhanced,
    /// progressive path tracing
    Pt,
    /// physically based spectral / ISO 12232:2019 camera sensor path tracing
    Pbr,
}

/// What the user chooses for the live view.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LiveSettings {
    pub preset: LivePreset,
    /// hold `target_frame_ms` by the samples per frame and the traced resolution while the camera moves; refine at rest
    pub adaptive: bool,
    pub target_frame_ms: f32,
    /// fraction of the window resolution the image is traced at (the adaptive mode lowers it while moving), 0.25 to 1
    pub resolution_scale: f32,
    /// the image stops refining at this many samples per pixel
    pub max_spp: u32,
    pub denoise: bool,
    pub color_mode: ColorMode,
    /// exposure of the cinematic mode [EV]
    pub exposure_ev: f32,
    /// enable 4-wavelength hero spectral transport across 380–780 nm (`FLAG_SPECTRAL`)
    pub spectral: bool,
    /// physical camera exposure settings used when `color_mode == ColorMode::PhysicalSensor` or `preset == LivePreset::Pbr`
    pub phys_cam: super::pt::PhysicalCameraSettings,
    pub shadows: bool,
    /// ambient occlusion: the environment light is tested for occlusion
    pub ao: bool,
    /// secondary bounces (off: direct light only)
    pub reflections: bool,
    /// the volume of the scene (`scene.media`, already scaled by `opacity`): only its choice (`None`: no volume) is read here
    pub volume: VolumeSetting,
    /// lighting environment of the path tracer (preset, HDRI, intensity, rotation, sun, ground); the default is the key light
    pub env: EnvSettings,
}

impl Default for LiveSettings {
    fn default() -> Self {
        LiveSettings {
            preset: LivePreset::Raster,
            adaptive: true,
            target_frame_ms: 33.0,
            resolution_scale: 1.0,
            max_spp: 256,
            denoise: true,
            color_mode: ColorMode::DataFaithful,
            exposure_ev: 0.0,
            spectral: false,
            phys_cam: super::pt::PhysicalCameraSettings::default(),
            shadows: true,
            ao: true,
            reflections: true,
            volume: VolumeSetting::default(),
            env: EnvSettings::default(),
        }
    }
}

/// What the last frame did.
#[derive(Clone, Debug, Default, Serialize)]
pub struct LiveStatus {
    /// "T1", "T2" or "raster"
    pub tier: String,
    /// how the geometry reached the GPU: "raster", "BVH build", "BVH refit"
    pub geometry_path: String,
    /// samples per pixel in the image shown
    pub spp: u32,
    /// time of a frame [ms]: the GPU time of the tracing and denoising passes when the device has timestamps, else the period of the frames
    pub frame_ms: f32,
    pub gpu_ms: Option<f32>,
    /// of the window resolution
    pub resolution_scale: f32,
    pub traced_size: [u32; 2],
    /// the image has reached `max_spp` at rest: nothing is recorded until something changes
    pub converged: bool,
    pub denoised: bool,
    /// CPU time of the last scene conversion and BVH refit or build [ms] (0: the revision was the same)
    pub scene_ms: f32,
    /// what the renderer could not do (a volume the denoiser does not filter, the T2 fallback) or preparation message
    pub note: String,
    /// true while shaders, pipelines, BVH, or self-test are being prepared on a background worker thread
    pub preparing: bool,
}

// ------------------------------------------------------------------------------------------------ small helpers

/// `cam` of the viewer (points) for an image of `w` x `h` pixels: focal length, scale and view axis in pixels, the viewport at the
/// origin.
fn pixel_cam(cam: &Cam, w: u32, h: u32) -> Cam {
    let k = w as f64 / (cam.view.width() as f64).max(1e-6);
    Cam {
        focal: cam.focal * k,
        ortho_scale: cam.ortho_scale * k,
        c: emath::Pos2::new(
            ((cam.c.x - cam.view.min.x) as f64 * k) as f32,
            ((cam.c.y - cam.view.min.y) as f64 * k) as f32,
        ),
        view: emath::Rect::from_min_size(emath::Pos2::ZERO, emath::Vec2::new(w as f32, h as f32)),
        ..*cam
    }
}

type CamBits = [u64; 22];

fn cam_bits(c: &Cam) -> CamBits {
    let mut v = [0u64; 22];
    let mut i = 0;
    let mut put = |x: f64| {
        v[i] = x.to_bits();
        i += 1;
    };
    for a in [c.eye, c.r, c.u, c.f] {
        for x in a {
            put(x);
        }
    }
    put(c.focal);
    put(c.ortho_scale);
    put(c.ortho_inv_far);
    put(c.c.x as f64);
    put(c.c.y as f64);
    put(c.view.min.x as f64);
    put(c.view.min.y as f64);
    put(c.view.max.x as f64);
    put(c.view.max.y as f64);
    put(if c.ortho { 1.0 } else { 0.0 });
    v
}

/// A copy of the parts of a scene the renderers read (`RenderScene` is not `Clone`).
fn copy_scene(sc: &RenderScene) -> RenderScene {
    let mut c = RenderScene::new(&sc.camera, sc.lod, sc.cmap);
    c.light = sc.light;
    c.tris = sc.tris.clone();
    c.spheres = sc.spheres.clone();
    c.segs = sc.segs.clone();
    c.legend = sc.legend;
    c.media = sc.media.clone();
    c.looks = sc.looks.clone();
    c.tex_corners = sc.tex_corners.clone();
    c.base_dir = sc.base_dir.clone();
    c
}

/// The traced image size for a window of `w` x `h` pixels at a resolution scale.
fn traced_size(w: u32, h: u32, scale: f32) -> (u32, u32) {
    let mut s = scale.clamp(0.25, 1.0) as f64;
    let px = w as f64 * h as f64 * s * s;
    if px > MAX_TRACED_PX {
        s *= (MAX_TRACED_PX / px).sqrt();
    }
    (((w as f64 * s).round() as u32).max(1), ((h as f64 * s).round() as u32).max(1))
}

// ------------------------------------------------------------------------------------------------ blit pipelines

/// Copies a source (the denoiser's result buffer or the raster's color texture) to the output texture, with exact 1:1 copy or edge-adaptive Lanczos2 upscaling.
struct BlitPipe {
    bgl: wgpu::BindGroupLayout,
    pipe: wgpu::RenderPipeline,
}

impl BlitPipe {
    fn new(
        rd: &RenderDevice,
        label: &str,
        variant: &str,
        fs_entry: &str,
        source: wgpu::BindingType,
        format: wgpu::TextureFormat,
    ) -> Result<Self, String> {
        let src = format!("{BLIT_COMMON}\n{variant}");
        with_error_scopes(rd, || {
            let bgl = rd.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: std::num::NonZeroU64::new(32),
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: source,
                        count: None,
                    },
                ],
            });
            let layout = rd.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
            let module = rd.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
            let pipe = rd.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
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
                    entry_point: Some(fs_entry),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            });
            BlitPipe { bgl, pipe }
        })
        .map_err(|e| format!("{label}: {e}"))
    }
}

/// The texture the application samples.
struct OutTex {
    _tex: wgpu::Texture,
    view: wgpu::TextureView,
    w: u32,
    h: u32,
}

// ------------------------------------------------------------------------------------------------ GPU timestamps

/// Two timestamps per traced frame (the first pass, the end of the last), read back with a latency of two frames.
struct Timestamps {
    qs: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    read: [wgpu::Buffer; 3],
    /// 0 idle, 1 mapping, 2 mapped, 3 failed
    state: [Arc<AtomicU8>; 3],
    /// a copy into the slot was recorded and its result is not read yet
    pending: [bool; 3],
    next: usize,
    use_slot: Option<usize>,
    period_ns: f32,
    last_ms: Option<f32>,
}

impl Timestamps {
    fn new(rd: &RenderDevice) -> Result<Self, String> {
        with_error_scopes(rd, || {
            let qs = rd.device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("live timestamps"),
                ty: wgpu::QueryType::Timestamp,
                count: 2,
            });
            let resolve = buffer_empty(
                rd,
                "live ts resolve",
                wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                16,
            );
            let mk = |i: usize| {
                buffer_empty(
                    rd,
                    &format!("live ts read {i}"),
                    wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    16,
                )
            };
            Timestamps {
                qs,
                resolve,
                read: [mk(0), mk(1), mk(2)],
                state: [Arc::new(AtomicU8::new(0)), Arc::new(AtomicU8::new(0)), Arc::new(AtomicU8::new(0))],
                pending: [false; 3],
                next: 0,
                use_slot: None,
                period_ns: rd.queue.get_timestamp_period(),
                last_ms: None,
            }
        })
    }

    /// Reads the finished results, asks for the ones of the last frame and picks the slot of this frame.
    fn collect(&mut self, rd: &RenderDevice) {
        let _ = rd.device.poll(wgpu::PollType::Poll);
        for i in 0..3 {
            match self.state[i].load(Ordering::Acquire) {
                2 => {
                    let bytes = self.read[i].slice(..).get_mapped_range().map(|v| v.to_vec()).ok();
                    self.read[i].unmap();
                    if let Some(b) = bytes
                        && b.len() >= 16
                    {
                        let t0 = u64::from_le_bytes(b[0..8].try_into().unwrap_or([0; 8]));
                        let t1 = u64::from_le_bytes(b[8..16].try_into().unwrap_or([0; 8]));
                        if t1 > t0 {
                            self.last_ms = Some(((t1 - t0) as f64 * self.period_ns as f64 * 1e-6) as f32);
                        }
                    }
                    self.state[i].store(0, Ordering::Release);
                    self.pending[i] = false;
                }
                3 => {
                    self.state[i].store(0, Ordering::Release);
                    self.pending[i] = false;
                }
                _ => {}
            }
        }
        for i in 0..3 {
            if self.pending[i] && self.state[i].load(Ordering::Acquire) == 0 {
                self.state[i].store(1, Ordering::Release);
                let st = self.state[i].clone();
                self.read[i].slice(..).map_async(wgpu::MapMode::Read, move |r| {
                    st.store(if r.is_ok() { 2 } else { 3 }, Ordering::Release);
                });
            }
        }
        let i = self.next;
        self.use_slot = (self.state[i].load(Ordering::Acquire) == 0 && !self.pending[i]).then_some(i);
    }

    fn begin(&self) -> wgpu::ComputePassTimestampWrites<'_> {
        wgpu::ComputePassTimestampWrites {
            query_set: &self.qs,
            beginning_of_pass_write_index: Some(0),
            end_of_pass_write_index: None,
        }
    }

    fn end(&self) -> wgpu::ComputePassTimestampWrites<'_> {
        wgpu::ComputePassTimestampWrites {
            query_set: &self.qs,
            beginning_of_pass_write_index: None,
            end_of_pass_write_index: Some(1),
        }
    }

    /// Records the copy of the two timestamps to the slot of this frame (when it is free).
    fn finish(&mut self, enc: &mut wgpu::CommandEncoder) {
        if let Some(i) = self.use_slot.take() {
            enc.resolve_query_set(&self.qs, 0..2, &self.resolve, 0);
            enc.copy_buffer_to_buffer(&self.resolve, 0, &self.read[i], 0, 16);
            self.pending[i] = true;
            self.next = (i + 1) % 3;
        }
    }
}

// ------------------------------------------------------------------------------------------------ adaptive controller

/// What a frame is rendered with.
struct Plan {
    /// multiplier of `resolution_scale`
    scale: f32,
    spp: u32,
}

/// Holds the target frame time by the samples per frame and the traced resolution. While the camera moves it steps the resolution
/// down (1, 0.75, 0.5 of the user's scale) after the samples are at 1 and up again before the samples grow; at rest it keeps the full
/// resolution and grows the samples. The measure is the GPU time of the passes (timestamps) or, without them, the period of the
/// frames: that one cannot show headroom below the display rate, so the controller then probes upwards when the period is at the best
/// one seen, and backs off for a while after an overshoot.
#[derive(Default)]
struct Controller {
    step: usize,
    spp: u32,
    ema: Option<f32>,
    cooldown: u32,
    best: f32,
    block: u32,
}

impl Controller {
    fn plan(
        &mut self,
        s: &LiveSettings,
        pt: bool,
        interacting: bool,
        allow_scale_step: bool,
        metric_ms: Option<f32>,
        gpu: bool,
    ) -> Plan {
        let (cap_move, cap_rest) = if pt { (4, 16) } else { (2, 8) };
        let cap = if interacting { cap_move } else { cap_rest };
        if !s.adaptive {
            self.step = 0;
            self.spp = if interacting {
                1
            } else if pt {
                8
            } else {
                4
            };
            return Plan { scale: 1.0, spp: self.spp };
        }
        if !allow_scale_step {
            // Lock resolution scale during continuous scene animation (no active camera drag)
            // so SCALE_STEPS transitions never trigger full-screen FL_RESET wipes mid-playback.
            self.step = 0;
        }
        self.spp = self.spp.max(1);
        if let Some(m) = metric_ms {
            let e = match self.ema {
                Some(e) => 0.75 * e + 0.25 * m,
                None => m,
            };
            self.ema = Some(e);
            self.best = if self.best > 0.0 { (self.best * 1.002).min(e) } else { e };
            if self.cooldown > 0 {
                self.cooldown -= 1;
            } else {
                let target = s.target_frame_ms.max(1.0);
                let over = e > target * 1.15;
                let room =
                    if gpu { e < target * 0.7 } else { self.block == 0 && e <= target * 1.15 && e < self.best * 1.06 };
                if over {
                    if self.spp > 1 {
                        self.spp = (self.spp / 2).max(1);
                    } else if interacting && allow_scale_step && self.step + 1 < SCALE_STEPS.len() {
                        self.step += 1;
                    }
                    self.cooldown = 5;
                    self.ema = None;
                    if !gpu {
                        self.block = 90;
                    }
                } else if room {
                    if interacting && allow_scale_step && self.step > 0 {
                        self.step -= 1;
                    } else if self.spp < cap {
                        self.spp = (self.spp * 2).min(cap);
                    }
                    self.cooldown = 8;
                    self.ema = None;
                }
            }
        }
        self.block = self.block.saturating_sub(1);
        self.spp = self.spp.clamp(1, cap);
        Plan { scale: if interacting && allow_scale_step { SCALE_STEPS[self.step] } else { 1.0 }, spp: self.spp }
    }
}

// ------------------------------------------------------------------------------------------------ traced state

/// What decides whether the history of the denoiser is still valid.
#[derive(Clone, Debug, PartialEq)]
struct Cfg {
    w: u32,
    h: u32,
    ws: u32,
    hs: u32,
    preset: LivePreset,
    mode: ColorMode,
    exposure_bits: u32,
    spectral: bool,
    phys_bits: [u32; 6],
    shadows: bool,
    ao: bool,
    reflections: bool,
    denoise: bool,
    volume: bool,
}

/// What a frame has to match for a converged image to stay as it is.
#[derive(Clone, PartialEq)]
struct RestKey {
    settings: LiveSettings,
    cam: CamBits,
    revision: u64,
    w: u32,
    h: u32,
}

enum SceneSync {
    Same,
    Refit,
    Rebuilt,
}

struct Traced {
    tracer: Arc<PathTracer>,
    denoiser: Arc<Denoiser>,
    scene: Option<PtScene>,
    scene_rev: Option<u64>,
    /// the scene of the revision has no geometry
    empty: bool,
    tier: Tier,
    force_t1: bool,
    tested: bool,
    tested_t2: bool,
    live: Option<PtLiveTargets>,
    dn: Option<DenoiseTargets>,
    /// pixels the buffers were created for
    cap: [u32; 2],
    /// slot of the G-buffer and of the history of the next frame
    parity: usize,
    prev_cam: Option<PtCamera>,
    prev_cfg: Option<Cfg>,
    sample0: u32,
    acc_spp: u32,
    /// frames of the running mean of a static view
    refine: u32,
    need_reset: bool,
    path: String,
    scene_ms: f32,
    note: String,
    /// the environment of the lighting on the GPU (None: no scene yet)
    env: Option<EnvSettings>,
    /// why the environment could not be used (empty: it is used)
    env_note: String,
}

struct InitReady {
    traced: Traced,
    blit_buf: BlitPipe,
}

struct SceneBuildReady {
    revision: u64,
    env: EnvSettings,
    scene: Option<PtScene>,
    empty: bool,
    tier: Tier,
    force_t1: bool,
    tested: bool,
    tested_t2: bool,
    path: String,
    scene_ms: f32,
    note: String,
    env_note: String,
}

struct AsyncJob<T> {
    result: Arc<Mutex<Option<Result<T, String>>>>,
    cancel: Arc<AtomicBool>,
}

impl<T> AsyncJob<T> {
    fn poll(&self) -> Option<Result<T, String>> {
        self.result.try_lock().ok().and_then(|mut g| g.take())
    }

    fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unexpected panic".to_string()
    }
}

/// The state shared with the picking of a hover or click.
#[derive(Default)]
struct PickCtx {
    scene: Option<Arc<RenderScene>>,
    cam: Option<Cam>,
    w: u32,
    h: u32,
    revision: u64,
    interacting: bool,
    raster: Option<GpuRaster>,
    cache: Option<((u64, CamBits, u32, u32, u32, u32), Option<u32>)>,
}

// ------------------------------------------------------------------------------------------------ the renderer

/// The live renderer of one 3D view (`Send + Sync`: the application keeps it in the callback resources of egui-wgpu).
pub struct LiveRenderer {
    rd: Arc<RenderDevice>,
    out_format: wgpu::TextureFormat,
    out_srgb: bool,
    scene: Option<Arc<RenderScene>>,
    revision: u64,
    raster: Option<GpuRaster>,
    blit_buf: Option<BlitPipe>,
    blit_tex: Option<BlitPipe>,
    blit_uniform: wgpu::Buffer,
    out: Option<OutTex>,
    texture_gen: u64,
    traced: Option<Traced>,
    init_job: Option<AsyncJob<InitReady>>,
    scene_job: Option<(u64, EnvSettings, AsyncJob<SceneBuildReady>)>,
    ts: Option<Timestamps>,
    ctl: Controller,
    status: LiveStatus,
    last_render: Option<Instant>,
    rest: Option<RestKey>,
    pick: Mutex<PickCtx>,
}

impl LiveRenderer {
    /// A renderer on the device of the application. `target_format` is the format of the surface the output is drawn to (an sRGB
    /// surface encodes on write, so the output texture is sRGB too and holds the same bytes). The traced presets compile their
    /// pipelines on first use.
    pub fn new(
        adapter: &wgpu::Adapter,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target_format: wgpu::TextureFormat,
    ) -> Result<Self, String> {
        let rd = Arc::new(RenderDevice::from_shared(adapter, device, queue));
        let out_srgb = target_format.is_srgb();
        let out_format = if out_srgb { wgpu::TextureFormat::Rgba8UnormSrgb } else { wgpu::TextureFormat::Rgba8Unorm };
        let blit_uniform =
            buffer_empty(&rd, "live blit", wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, 32);
        let ts = if rd.request.timestamps { Timestamps::new(&rd).ok() } else { None };
        Ok(LiveRenderer {
            rd,
            out_format,
            out_srgb,
            scene: None,
            revision: 0,
            raster: None,
            blit_buf: None,
            blit_tex: None,
            blit_uniform,
            out: None,
            texture_gen: 0,
            traced: None,
            init_job: None,
            scene_job: None,
            ts,
            ctl: Controller::default(),
            status: LiveStatus::default(),
            last_render: None,
            rest: None,
            pick: Mutex::new(PickCtx::default()),
        })
    }

    /// Takes the scene of `revision`. The same revision is a no-op (the scene is not copied, converted or uploaded until the next
    /// [`render`](Self::render) of a new revision).
    pub fn set_scene(&mut self, scene: &RenderScene, revision: u64) {
        if self.scene.is_some() && self.revision == revision {
            return;
        }
        self.scene = Some(Arc::new(copy_scene(scene)));
        self.revision = revision;
    }

    /// As [`set_scene`](Self::set_scene) without the copy of the scene.
    pub fn set_scene_arc(&mut self, scene: &Arc<RenderScene>, revision: u64) {
        if self.scene.is_some() && self.revision == revision {
            return;
        }
        self.scene = Some(scene.clone());
        self.revision = revision;
    }

    /// Forgets the accumulated image and the history of the denoiser: the next frame starts again.
    pub fn reset(&mut self) {
        if let Some(t) = self.traced.as_mut() {
            t.need_reset = true;
        }
        self.rest = None;
    }

    /// What the last frame did.
    pub fn status(&self) -> LiveStatus {
        self.status.clone()
    }

    /// Changes whenever the output texture is replaced (a new size): the application's bind group of it must be made again.
    pub fn texture_generation(&self) -> u64 {
        self.texture_gen
    }

    /// View of the current output texture (valid after [`render`](Self::render) succeeds).
    pub fn output_view(&self) -> Option<&wgpu::TextureView> {
        self.out.as_ref().map(|o| &o.view)
    }

    /// The adapter in use.
    pub fn adapter(&self) -> String {
        self.rd.caps.adapter.name.clone()
    }

    /// The packed pick id ([`super::scene::PickSubId`]) of the surface at pixel (`x`, `y`) of the last image (an ID pass of the GPU
    /// raster, no depth), `None` on the background. Blocks for one texel of the GPU: for a click or the hover of a resting camera; while
    /// the camera moves it returns the last answer.
    pub fn pick(&self, x: u32, y: u32) -> Option<u32> {
        let mut c = self.pick.lock().ok()?;
        let scene = c.scene.clone()?;
        let cam = c.cam?;
        let (w, h) = (c.w, c.h);
        let key = (c.revision, cam_bits(&cam), w, h, x, y);
        if let Some((k, v)) = &c.cache
            && (*k == key || c.interacting)
        {
            return *v;
        }
        if c.interacting {
            return None;
        }
        if c.raster.is_none() {
            c.raster = GpuRaster::new(&self.rd).ok();
        }
        let px = pixel_cam(&cam, w, h);
        let v = c.raster.as_mut()?.pick_pixel(&self.rd, &scene, &px, w as usize, h as usize, x, y).ok().flatten();
        c.cache = Some((key, v));
        v
    }

    /// Records one frame into `enc` (the encoder of the application's paint callback) and returns the texture to draw: premultiplied
    /// alpha, gamma-encoded, `w` x `h` pixels, filterable. `cam` is the viewer's camera in points over the rectangle `cam.view`
    /// that the image covers. `interacting` is true while the camera or the data moves.
    pub fn render(
        &mut self,
        enc: &mut wgpu::CommandEncoder,
        cam: &Cam,
        w: u32,
        h: u32,
        settings: &LiveSettings,
        interacting: bool,
    ) -> Result<&wgpu::TextureView, String> {
        let t0 = Instant::now();
        let (w, h) = (w.max(1), h.max(1));
        let lim = self.rd.device.limits().max_texture_dimension_2d;
        if w > lim || h > lim {
            return Err(format!("live render: the image of {w} x {h} pixels exceeds the texture limit of {lim}"));
        }
        let scene = self.scene.clone().ok_or("live render: no scene (set_scene first)")?;
        if let Ok(mut c) = self.pick.lock() {
            c.scene = Some(scene.clone());
            c.cam = Some(*cam);
            c.w = w;
            c.h = h;
            c.revision = self.revision;
            c.interacting = interacting;
        }
        let key = RestKey { settings: settings.clone(), cam: cam_bits(cam), revision: self.revision, w, h };
        if !interacting && self.rest.as_ref() == Some(&key) && self.out.is_some() {
            // converged and nothing changed: the output texture still holds the image
            return self.out.as_ref().map(|o| &o.view).ok_or_else(|| "live render: no output".to_string());
        }
        self.rest = None;
        self.ensure_out(w, h)?;
        let dt_ms = self.last_render.map(|t| t.elapsed().as_secs_f32() * 1e3);
        self.last_render = Some(t0);
        if settings.preset == LivePreset::Raster {
            if let Some(j) = self.init_job.take() {
                j.cancel();
            }
            if let Some((_, _, j)) = self.scene_job.take() {
                j.cancel();
            }
            self.render_raster(enc, &scene, cam, w, h)?;
            self.status.frame_ms = t0.elapsed().as_secs_f32() * 1e3;
        } else {
            let cpu_ms = dt_ms.filter(|d| *d < 250.0);
            self.render_traced(enc, &scene, cam, w, h, settings, interacting, cpu_ms)?;
            if self.status.converged && !self.status.preparing {
                self.rest = Some(key);
            }
        }
        self.out.as_ref().map(|o| &o.view).ok_or_else(|| "live render: no output".to_string())
    }

    fn ensure_out(&mut self, w: u32, h: u32) -> Result<(), String> {
        if self.out.as_ref().is_some_and(|o| o.w == w && o.h == h) {
            return Ok(());
        }
        let tex = self.rd.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("live output"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.out_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = tex.create_view(&Default::default());
        self.out = Some(OutTex { _tex: tex, view, w, h });
        self.texture_gen += 1;
        // the content of the new texture is empty: a converged image must be drawn again
        self.rest = None;
        if let Some(t) = self.traced.as_mut() {
            t.need_reset = true;
        }
        Ok(())
    }

    /// Records the draw of `resource` (`src_w` x `src_h`) into the output texture.
    fn encode_blit(
        &self,
        enc: &mut wgpu::CommandEncoder,
        pipe: &BlitPipe,
        resource: wgpu::BindingResource<'_>,
        src: [u32; 2],
    ) -> Result<(), String> {
        let out = self.out.as_ref().ok_or("live render: no output texture")?;
        let u: [f32; 8] = [
            src[0] as f32,
            src[1] as f32,
            out.w as f32,
            out.h as f32,
            if self.out_srgb { 1.0 } else { 0.0 },
            0.0,
            0.0,
            0.0,
        ];
        self.rd.queue.write_buffer(&self.blit_uniform, 0, bytemuck::cast_slice(&u));
        let bind = self.rd.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("live blit"),
            layout: &pipe.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.blit_uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource },
            ],
        });
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("live blit"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &out.view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&pipe.pipe);
        pass.set_bind_group(0, &bind, &[]);
        pass.draw(0..3, 0..1);
        Ok(())
    }

    fn render_raster(
        &mut self,
        enc: &mut wgpu::CommandEncoder,
        scene: &Arc<RenderScene>,
        cam: &Cam,
        w: u32,
        h: u32,
    ) -> Result<(), String> {
        if self.raster.is_none() {
            self.raster = Some(GpuRaster::new(&self.rd)?);
        }
        if self.blit_tex.is_none() {
            let src = wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            };
            self.blit_tex =
                Some(BlitPipe::new(&self.rd, "live blit texture", BLIT_TEX, "fs_tex", src, self.out_format)?);
        }
        let px = pixel_cam(cam, w, h);
        let rd = self.rd.clone();
        let ms = match self.raster.as_mut() {
            Some(r) => r.record_live(&rd, enc, scene, &px, w as usize, h as usize)?,
            None => 0.0,
        };
        let view = self.raster.as_ref().and_then(|r| r.color_view()).ok_or("live render: the raster has no target")?;
        let pipe = self.blit_tex.as_ref().ok_or("live render: no blit pipeline")?;
        self.encode_blit(enc, pipe, wgpu::BindingResource::TextureView(view), [w, h])?;
        self.status = LiveStatus {
            tier: "raster".to_string(),
            geometry_path: "raster".to_string(),
            spp: 1,
            frame_ms: ms as f32,
            gpu_ms: None,
            resolution_scale: 1.0,
            traced_size: [w, h],
            converged: false,
            denoised: false,
            scene_ms: ms as f32,
            note: String::new(),
            preparing: false,
        };
        Ok(())
    }

    /// Validates device capability and starts off-thread initialization of the tracer, denoiser,
    /// initial scene BVH, and self-test so the UI thread never blocks on shader compilation or GPU polls.
    fn start_init_job(&mut self, scene: &Arc<RenderScene>, cam: &Cam, s: &LiveSettings) -> Result<(), String> {
        if is_dx12_fxc(&self.rd.adapter) {
            return Err("DirectX 12 DXC shader compiler unavailable; staying in Raster mode".to_string());
        }
        if self.rd.request.max_storage_buffers_per_shader_stage < MIN_STORAGE_BUFFERS_T1 {
            return Err(format!(
                "the path tracer needs {} storage buffers per shader stage, the device allows {}",
                MIN_STORAGE_BUFFERS_T1, self.rd.request.max_storage_buffers_per_shader_stage
            ));
        }
        if let Some(why) = self.rd.lost() {
            return Err(format!("graphics device lost: {why}"));
        }
        let result: Arc<Mutex<Option<Result<InitReady, String>>>> = Arc::new(Mutex::new(None));
        let cancel = Arc::new(AtomicBool::new(false));
        let res_slot = result.clone();
        let cancel_flag = cancel.clone();
        let rd = self.rd.clone();
        let out_format = self.out_format;
        let scene = scene.clone();
        let revision = self.revision;
        let cam = *cam;
        let env_cfg = s.env.clone();
        std::thread::Builder::new()
            .name("omp-live-gpu-prep".to_string())
            .spawn(move || {
                let outcome =
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<InitReady, String> {
                        if cancel_flag.load(Ordering::Relaxed) {
                            return Err("cancelled".to_string());
                        }
                        let tracer = Arc::new(PathTracer::new(rd.clone())?);
                        if cancel_flag.load(Ordering::Relaxed) {
                            return Err("cancelled".to_string());
                        }
                        let denoiser = Arc::new(Denoiser::new(&rd)?);
                        if cancel_flag.load(Ordering::Relaxed) {
                            return Err("cancelled".to_string());
                        }
                        let src = wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        };
                        let blit_buf = BlitPipe::new(&rd, "live blit buffer", BLIT_BUF, "fs_buf", src, out_format)?;
                        let built = build_scene_for_worker(
                            &rd,
                            &tracer,
                            &denoiser,
                            &scene,
                            revision,
                            &cam,
                            &env_cfg,
                            false,
                            false,
                            false,
                            false,
                            &cancel_flag,
                        )?;
                        Ok(InitReady {
                            blit_buf,
                            traced: Traced {
                                tracer,
                                denoiser,
                                scene: built.scene,
                                scene_rev: Some(built.revision),
                                empty: built.empty,
                                tier: built.tier,
                                force_t1: built.force_t1,
                                tested: built.tested,
                                tested_t2: built.tested_t2,
                                live: None,
                                dn: None,
                                cap: [0, 0],
                                parity: 0,
                                prev_cam: None,
                                prev_cfg: None,
                                sample0: 0,
                                acc_spp: 0,
                                refine: 0,
                                need_reset: true,
                                path: built.path,
                                scene_ms: built.scene_ms,
                                note: built.note,
                                env: Some(built.env),
                                env_note: built.env_note,
                            },
                        })
                    }));
                let final_res = match outcome {
                    Ok(r) => r,
                    Err(p) => Err(format!("GPU renderer initialization panicked: {}", panic_message(p))),
                };
                if let Ok(mut g) = res_slot.lock() {
                    *g = Some(final_res);
                }
            })
            .map_err(|e| format!("cannot start GPU renderer worker thread: {e}"))?;
        self.init_job = Some(AsyncJob { result, cancel });
        Ok(())
    }

    /// Starts an off-thread scene BVH build, GPU upload, and self-test (when needed) for `revision` + `env`.
    fn start_scene_job(
        &mut self,
        tr: &Traced,
        scene: &Arc<RenderScene>,
        cam: &Cam,
        env_cfg: &EnvSettings,
        degraded_refit: bool,
    ) -> Result<(), String> {
        let result: Arc<Mutex<Option<Result<SceneBuildReady, String>>>> = Arc::new(Mutex::new(None));
        let cancel = Arc::new(AtomicBool::new(false));
        let res_slot = result.clone();
        let cancel_flag = cancel.clone();
        let rd = self.rd.clone();
        let tracer = tr.tracer.clone();
        let denoiser = tr.denoiser.clone();
        let scene = scene.clone();
        let revision = self.revision;
        let cam = *cam;
        let env_cloned = env_cfg.clone();
        let force_t1 = tr.force_t1;
        let tested = tr.tested;
        let tested_t2 = tr.tested_t2;
        std::thread::Builder::new()
            .name("omp-live-scene-build".to_string())
            .spawn(move || {
                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    build_scene_for_worker(
                        &rd,
                        &tracer,
                        &denoiser,
                        &scene,
                        revision,
                        &cam,
                        &env_cloned,
                        force_t1,
                        tested,
                        tested_t2,
                        degraded_refit,
                        &cancel_flag,
                    )
                }));
                let final_res = match outcome {
                    Ok(r) => r,
                    Err(p) => Err(format!("GPU scene build panicked: {}", panic_message(p))),
                };
                if let Ok(mut g) = res_slot.lock() {
                    *g = Some(final_res);
                }
            })
            .map_err(|e| format!("cannot start GPU scene worker thread: {e}"))?;
        self.scene_job = Some((revision, env_cfg.clone(), AsyncJob { result, cancel }));
        Ok(())
    }

    fn render_preparing(
        &mut self,
        enc: &mut wgpu::CommandEncoder,
        scene: &Arc<RenderScene>,
        cam: &Cam,
        w: u32,
        h: u32,
        msg: &str,
    ) -> Result<(), String> {
        self.render_raster(enc, scene, cam, w, h)?;
        self.status.preparing = true;
        self.status.note = msg.to_string();
        self.status.converged = false;
        Ok(())
    }

    fn hold_traced_frame(&mut self, enc: &mut wgpu::CommandEncoder, tr: &Traced, msg: &str) -> Result<bool, String> {
        if let (Some(live), Some(dn), Some(pipe)) = (&tr.live, &tr.dn, &self.blit_buf) {
            self.encode_blit(enc, pipe, dn.result.as_entire_binding(), [live.w, live.h])?;
            self.status.preparing = false;
            self.status.note = msg.to_string();
            self.status.converged = false;
            return Ok(true);
        }
        Ok(false)
    }

    fn render_traced(
        &mut self,
        enc: &mut wgpu::CommandEncoder,
        scene: &Arc<RenderScene>,
        cam: &Cam,
        w: u32,
        h: u32,
        s: &LiveSettings,
        interacting: bool,
        cpu_ms: Option<f32>,
    ) -> Result<(), String> {
        if self.traced.is_none() {
            if let Some(job) = &self.init_job {
                if let Some(res) = job.poll() {
                    self.init_job = None;
                    let ready = res?;
                    self.blit_buf = Some(ready.blit_buf);
                    self.traced = Some(ready.traced);
                } else {
                    return self.render_preparing(enc, scene, cam, w, h, "Preparing GPU renderer…");
                }
            } else {
                self.start_init_job(scene, cam, s)?;
                return self.render_preparing(enc, scene, cam, w, h, "Preparing GPU renderer…");
            }
        }
        // Poll any in-flight background scene rebuild before touching `self.traced`.
        let mut built_just_arrived = false;
        if let Some((_job_rev, job_env, job)) = &self.scene_job {
            if let Some(res) = job.poll() {
                self.scene_job = None;
                let mut built = res?;
                if let Some(tr) = self.traced.as_mut() {
                    let mut final_rev = built.revision;
                    // If animation advanced while the fresh BVH topology was building, immediately
                    // refit the newly built BVH onto the latest frame so playback never snaps back.
                    if built.revision != self.revision
                        && built.env == s.env
                        && let Some(sc) = built.scene.as_mut()
                    {
                        let geom = PtGeometry::from_render_scene(scene, cam);
                        if let Ok(lighting) = env::lighting(&s.env, scene.light, scene.base_dir.as_deref()) {
                            let a = tr.tracer.try_refit(sc, &geom, &lighting);
                            if matches!(a, RefitAttempt::Refit(_) | RefitAttempt::Degraded) {
                                sc.record_updates(&self.rd, enc);
                                final_rev = self.revision;
                            }
                        }
                    }
                    tr.scene = built.scene;
                    tr.scene_rev = Some(final_rev);
                    tr.empty = built.empty;
                    tr.tier = built.tier;
                    tr.force_t1 = built.force_t1;
                    tr.tested = built.tested;
                    tr.tested_t2 = built.tested_t2;
                    tr.path = built.path;
                    tr.scene_ms = built.scene_ms;
                    tr.note = built.note;
                    tr.env = Some(built.env);
                    tr.env_note = built.env_note;
                    tr.need_reset = true;
                    built_just_arrived = true;
                }
            } else if *job_env != s.env {
                // Only cancel when the environment itself changed; during animation let the in-flight
                // BVH topology build finish so it can immediately be refitted onto the latest frame.
                if let Some((_, _, old)) = self.scene_job.take() {
                    old.cancel();
                }
            }
        }
        let mut tr = self.traced.take().ok_or("live render: no tracer")?;
        let res = self.traced_frame(&mut tr, enc, scene, cam, w, h, s, interacting, cpu_ms, built_just_arrived);
        self.traced = Some(tr);
        res
    }

    fn traced_frame(
        &mut self,
        tr: &mut Traced,
        enc: &mut wgpu::CommandEncoder,
        scene: &Arc<RenderScene>,
        cam: &Cam,
        w: u32,
        h: u32,
        s: &LiveSettings,
        interacting: bool,
        cpu_ms: Option<f32>,
        built_just_arrived: bool,
    ) -> Result<(), String> {
        let rd = self.rd.clone();
        let pt = matches!(s.preset, LivePreset::Pt | LivePreset::Pbr);
        let eff_mode = if s.preset == LivePreset::Pbr { ColorMode::PhysicalSensor } else { s.color_mode };
        let eff_spectral = s.spectral || s.preset == LivePreset::Pbr;

        // the scene of this revision on the GPU: refitted when only the positions moved
        // a new environment replaces the lighting: the scene is updated (refit or rebuild) and the accumulation restarts
        let mut env_changed = tr.env.as_ref() != Some(&s.env);
        if env_changed {
            tr.need_reset = true;
        }
        // a new environment of the same scene keeps the geometry: when the map stays (intensity, rotation, sun, ground and the
        // presets without a map are frame constants) only the lights are replaced, without converting or uploading the scene
        if env_changed
            && tr.scene_rev == Some(self.revision)
            && let Some(sc) = tr.scene.as_mut()
            && let Ok(l) = env::lighting(&s.env, scene.light, scene.base_dir.as_deref())
            && tr.tracer.set_lighting(sc, &l)
        {
            tr.env_note.clear();
            tr.env = Some(s.env.clone());
            env_changed = false;
        }
        let sync = if built_just_arrived && !env_changed {
            // A fresh background BVH just arrived: always trace it on this frame so topology-changing
            // animations (e.g. liquid meshes, varying particle/contact counts) never livelock in
            // hold_traced_frame, while kicking off the next revision's rebuild in the background.
            if tr.scene_rev != Some(self.revision) && self.scene_job.is_none() {
                self.start_scene_job(tr, scene, cam, &s.env, false)?;
            }
            SceneSync::Rebuilt
        } else if tr.scene_rev != Some(self.revision) || env_changed {
            let t0 = Instant::now();
            if tr.tested && tr.scene.is_some() {
                let geom = PtGeometry::from_render_scene(scene, cam);
                if geom.tris.is_empty() && geom.spheres.is_empty() && geom.capsules.is_empty() {
                    tr.empty = true;
                    tr.scene = None;
                    tr.path = "no geometry".to_string();
                    tr.scene_rev = Some(self.revision);
                    tr.env = Some(s.env.clone());
                    tr.scene_ms = t0.elapsed().as_secs_f32() * 1e3;
                    SceneSync::Rebuilt
                } else {
                    let lighting = match env::lighting(&s.env, scene.light, scene.base_dir.as_deref()) {
                        Ok(l) => {
                            tr.env_note.clear();
                            l
                        }
                        Err(e) => {
                            tr.env_note = format!("environment '{}': {e}; using the default light", s.env.label());
                            PtLighting::key_light(scene.light)
                        }
                    };
                    let attempt = match tr.scene.as_mut() {
                        Some(sc) => {
                            let a = tr.tracer.try_refit(sc, &geom, &lighting);
                            if matches!(a, RefitAttempt::Refit(_) | RefitAttempt::Degraded) {
                                sc.record_updates(&rd, enc);
                            }
                            a
                        }
                        None => RefitAttempt::Incompatible,
                    };
                    match attempt {
                        RefitAttempt::Refit(st) => {
                            tr.path = format!("BVH refit {:.1} ms", st.ms);
                            tr.scene_rev = Some(self.revision);
                            tr.env = Some(s.env.clone());
                            tr.scene_ms = t0.elapsed().as_secs_f32() * 1e3;
                            if let Some(sc) = tr.scene.as_ref() {
                                tr.tier = if tr.force_t1 { Tier::T1 } else { tr.tracer.tier_for(sc, TierChoice::Auto) };
                            }
                            SceneSync::Refit
                        }
                        RefitAttempt::Degraded => {
                            if self.scene_job.is_none() {
                                self.start_scene_job(tr, scene, cam, &s.env, true)?;
                            }
                            // Once tr.scene is initialized, NEVER flash back to shadowless GpuRaster:
                            // try_refit already uploaded the valid refitted geometry, so keep tracing
                            // the live frame until the fresh SAH rebuild finishes in the background.
                            tr.path = "BVH refit (rebuilding)".to_string();
                            tr.scene_rev = Some(self.revision);
                            tr.env = Some(s.env.clone());
                            tr.scene_ms = t0.elapsed().as_secs_f32() * 1e3;
                            SceneSync::Refit
                        }
                        RefitAttempt::Incompatible => {
                            if self.scene_job.is_none() {
                                self.start_scene_job(tr, scene, cam, &s.env, false)?;
                            }
                            let cam_changed = tr.scene.as_ref().is_some_and(|sc| {
                                tr.prev_cam.as_ref().is_none_or(|prev| {
                                    let p0 = PtCamera::from_cam(
                                        &pixel_cam(cam, prev.width, prev.height),
                                        &sc.space(),
                                        prev.width,
                                        prev.height,
                                    );
                                    p0.o != prev.o
                                        || p0.f != prev.f
                                        || p0.r != prev.r
                                        || p0.u != prev.u
                                        || p0.scale != prev.scale
                                        || p0.ortho != prev.ortho
                                })
                            });
                            if !cam_changed && self.hold_traced_frame(enc, tr, "Updating GPU scene…")? {
                                return Ok(());
                            }
                            if tr.scene.is_some() {
                                tr.path = "BVH rebuilding".to_string();
                                SceneSync::Same
                            } else {
                                return self.render_preparing(enc, scene, cam, w, h, "Updating GPU scene…");
                            }
                        }
                    }
                }
            } else {
                // No scene yet or untested: build and self-test off the main UI thread.
                self.start_scene_job(tr, scene, cam, &s.env, false)?;
                return self.render_preparing(enc, scene, cam, w, h, "Updating GPU scene…");
            }
        } else {
            tr.scene_ms = 0.0;
            SceneSync::Same
        };

        if tr.empty || tr.scene.is_none() {
            // nothing to trace: an empty image
            self.clear_out(enc)?;
            self.status = LiveStatus {
                tier: tr.tier.label().to_string(),
                geometry_path: tr.path.clone(),
                resolution_scale: 1.0,
                traced_size: [w, h],
                converged: true,
                scene_ms: tr.scene_ms,
                ..Default::default()
            };
            return Ok(());
        }

        if !tr.tested || (tr.tier == Tier::T2 && !tr.tested_t2) {
            self.start_scene_job(tr, scene, cam, &s.env, false)?;
            return self.render_preparing(enc, scene, cam, w, h, "Preparing GPU renderer…");
        }
        let sc = tr.scene.as_ref().ok_or("live render: no scene")?;
        let has_volume = sc.has_volume();
        let has_scattering_volume = sc.has_scattering_volume();

        // quality of this frame
        if let Some(ts) = self.ts.as_mut() {
            ts.collect(&rd);
        }
        let gpu_ms = self.ts.as_ref().and_then(|t| t.last_ms);
        let metric = gpu_ms.or(cpu_ms);
        let cam_moved = tr.prev_cam.as_ref().is_none_or(|prev| {
            let p0 = PtCamera::from_cam(&pixel_cam(cam, prev.width, prev.height), &sc.space(), prev.width, prev.height);
            p0.o != prev.o || p0.f != prev.f || p0.r != prev.r || p0.u != prev.u || p0.scale != prev.scale || p0.ortho != prev.ortho
        });
        let allow_scale_step = interacting && cam_moved;
        let plan = self.ctl.plan(s, pt, interacting, allow_scale_step, metric, gpu_ms.is_some());
        let user_scale = s.resolution_scale.clamp(0.25, 1.0);
        let (ws, hs) = traced_size(w, h, user_scale * plan.scale);
        let (cap_w, cap_h) = traced_size(w, h, user_scale);
        if tr.live.is_none() || tr.dn.is_none() || tr.cap != [cap_w, cap_h] {
            tr.live = Some(PtLiveTargets::new(&rd, cap_w, cap_h)?);
            tr.dn = Some(DenoiseTargets::new(&rd, cap_w, cap_h)?);
            tr.cap = [cap_w, cap_h];
            tr.need_reset = true;
        }
        let (live, dn) = match (tr.live.as_mut(), tr.dn.as_mut()) {
            (Some(l), Some(d)) => (l, d),
            _ => return Err("live render: no targets".to_string()),
        };
        if (live.w, live.h) != (ws, hs) {
            if !live.set_size(ws, hs) || !dn.set_size(ws, hs) {
                return Err(format!("live render: {ws} x {hs} pixels do not fit the buffers of {cap_w} x {cap_h}"));
            }
        }

        // history: valid while the configuration, the render space and the surfaces stay; static: the same pixels
        let phys_bits = [
            s.phys_cam.aperture_f_stop.to_bits(),
            s.phys_cam.shutter_s.to_bits(),
            s.phys_cam.iso.to_bits(),
            s.phys_cam.focal_length_mm.to_bits(),
            s.phys_cam.vignetting.to_bits(),
            u32::from(s.phys_cam.sensor_noise),
        ];
        let cfg = Cfg {
            w,
            h,
            ws,
            hs,
            preset: s.preset,
            mode: eff_mode,
            exposure_bits: s.exposure_ev.to_bits(),
            spectral: eff_spectral,
            phys_bits,
            shadows: s.shadows,
            ao: s.ao,
            reflections: s.reflections,
            denoise: s.denoise,
            volume: has_volume,
        };
        let pcam = PtCamera::from_cam(&pixel_cam(cam, ws, hs), &sc.space(), ws, hs);
        let scene_changed = !matches!(sync, SceneSync::Same);
        // Reset temporal history whenever geometry/poses change (`SceneSync::Refit` or `Rebuilt`):
        // camera-only reprojection cannot track per-object motion or moving shadows on static
        // ground, so reusing history across dynamic animation frames leaves ghost trails.
        let reset = tr.need_reset
            || tr.prev_cfg.as_ref() != Some(&cfg)
            || scene_changed
            || tr.prev_cam.is_none();
        let static_ = !reset && !scene_changed && tr.prev_cam.as_ref() == Some(&pcam);
        let spp = plan.spp;
        if static_ {
            tr.acc_spp = tr.acc_spp.saturating_add(spp);
        } else {
            tr.acc_spp = spp;
            tr.refine = 0;
        }
        let converged = static_ && tr.acc_spp >= s.max_spp.max(1);

        let mut flags = denoise::FL_EDGE_BYPASS;
        match eff_mode {
            ColorMode::Cinematic => flags |= denoise::FL_CINEMATIC,
            ColorMode::PhysicalSensor => {
                flags |= denoise::FL_PHYSICAL;
                if s.phys_cam.sensor_noise {
                    flags |= denoise::FL_SENSOR_NOISE;
                }
            }
            _ => {}
        }
        if has_scattering_volume {
            // scattering media have no deterministic foreground separation: the frames are shown as they are and the running mean averages them
            flags |= denoise::FL_RAW;
        } else if s.denoise {
            flags |= denoise::FL_DENOISE;
        }
        if reset {
            flags |= denoise::FL_RESET;
        }
        if static_ {
            flags |= denoise::FL_STATIC | denoise::FL_REFINE;
        }
        let history_cap = if static_ { (s.max_spp.clamp(1, 1024)) as f32 } else { 12.0 };
        let alpha_min = if static_ { 1.0 / history_cap } else { 0.2 };
        let refine_count = if has_scattering_volume { tr.refine } else { tr.refine.min(REFINE_WINDOW) };

        let opts = PtOptions {
            spp,
            max_depth: match (pt, s.reflections) {
                (_, false) => 1,
                (true, true) => 6,
                (false, true) => 2,
            },
            seed: 1,
            mode: eff_mode,
            exposure_ev: s.exposure_ev,
            spectral: eff_spectral,
            phys_cam: s.phys_cam,
            tile: TILE,
            jitter: true,
            compensation: true,
            tier: TierChoice::Auto,
            live: true,
            shadows: s.shadows,
            ao: s.ao,
            ..Default::default()
        };
        let parity = tr.parity;
        let ts_begin = self.ts.as_ref().filter(|t| t.use_slot.is_some()).map(|t| t.begin());
        let ts_end = self.ts.as_ref().filter(|t| t.use_slot.is_some()).map(|t| t.end());
        tr.tracer.encode_live(
            enc,
            live,
            &PtLiveFrame {
                scene: sc,
                camera: &pcam,
                opts: &opts,
                tier: tr.tier,
                sample0: tr.sample0,
                spp,
                gbuf_index: parity,
            },
            ts_begin,
        )?;
        let prev = tr.prev_cam.unwrap_or(pcam);
        tr.denoiser.encode(
            &rd,
            enc,
            dn,
            &DenoiseInput { accum: &live.accum, gbuf: [&live.gbuf[parity], &live.gbuf[1 - parity]] },
            &DenoiseFrame {
                w: ws,
                h: hs,
                spp,
                flags,
                alpha_min,
                history_cap,
                exposure_ev: s.exposure_ev,
                physical_gain: s.phys_cam.exposure_gain(),
                vignetting: s.phys_cam.vignetting,
                refine_count,
                cur: &pcam,
                prev: &prev,
                parity,
                interacting,
            },
            ts_end,
        )?;
        if let Some(ts) = self.ts.as_mut() {
            ts.finish(enc);
        }
        let pipe = self.blit_buf.as_ref().ok_or("live render: no blit pipeline")?;
        self.encode_blit(enc, pipe, dn.result.as_entire_binding(), [ws, hs])?;

        tr.prev_cam = Some(pcam);
        tr.prev_cfg = Some(cfg);
        tr.parity = 1 - parity;
        tr.sample0 = tr.sample0.wrapping_add(spp);
        tr.need_reset = false;
        if static_ {
            tr.refine += 1;
        }
        let note = if !tr.env_note.is_empty() {
            tr.env_note.clone()
        } else if has_scattering_volume && s.denoise {
            "the denoiser does not filter scattering volumes".to_string()
        } else {
            tr.note.clone()
        };
        self.status = LiveStatus {
            tier: tr.tier.label().to_string(),
            geometry_path: tr.path.clone(),
            spp: tr.acc_spp,
            frame_ms: gpu_ms.or(self.ctl.ema).or(cpu_ms).unwrap_or(0.0),
            gpu_ms,
            resolution_scale: ws as f32 / w as f32,
            traced_size: [ws, hs],
            converged,
            denoised: flags & denoise::FL_DENOISE != 0,
            scene_ms: tr.scene_ms,
            note,
            preparing: false,
        };
        Ok(())
    }

    /// An empty (transparent) output.
    fn clear_out(&self, enc: &mut wgpu::CommandEncoder) -> Result<(), String> {
        let out = self.out.as_ref().ok_or("live render: no output texture")?;
        let _pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("live clear"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &out.view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        Ok(())
    }
}

impl Drop for LiveRenderer {
    fn drop(&mut self) {
        if let Some(j) = self.init_job.take() {
            j.cancel();
        }
        if let Some((_, _, j)) = self.scene_job.take() {
            j.cancel();
        }
    }
}

/// Converts `scene` to `PtGeometry`, builds the BVH + GPU buffers (and optional T2 acceleration
/// structures) and runs the 16 x 16 self-test on a background worker thread.
fn build_scene_for_worker(
    rd: &RenderDevice,
    tracer: &PathTracer,
    denoiser: &Denoiser,
    scene: &RenderScene,
    revision: u64,
    cam: &Cam,
    env_cfg: &EnvSettings,
    mut force_t1: bool,
    mut tested: bool,
    mut tested_t2: bool,
    degraded_refit: bool,
    cancel: &AtomicBool,
) -> Result<SceneBuildReady, String> {
    let t0 = Instant::now();
    let geom = PtGeometry::from_render_scene(scene, cam);
    if cancel.load(Ordering::Relaxed) {
        return Err("cancelled".to_string());
    }
    if geom.tris.is_empty() && geom.spheres.is_empty() && geom.capsules.is_empty() {
        return Ok(SceneBuildReady {
            revision,
            env: env_cfg.clone(),
            scene: None,
            empty: true,
            tier: Tier::T1,
            force_t1,
            tested,
            tested_t2,
            path: "no geometry".to_string(),
            scene_ms: t0.elapsed().as_secs_f32() * 1e3,
            note: String::new(),
            env_note: String::new(),
        });
    }
    let mut env_note = String::new();
    let lighting = match env::lighting(env_cfg, scene.light, scene.base_dir.as_deref()) {
        Ok(l) => l,
        Err(e) => {
            env_note = format!("environment '{}': {e}; using the default light", env_cfg.label());
            PtLighting::key_light(scene.light)
        }
    };
    if cancel.load(Ordering::Relaxed) {
        return Err("cancelled".to_string());
    }
    let sc = tracer.prepare(&geom, &lighting, BuildQuality::Fast)?;
    if cancel.load(Ordering::Relaxed) {
        return Err("cancelled".to_string());
    }
    let mut tier = if force_t1 { Tier::T1 } else { tracer.tier_for(&sc, TierChoice::Auto) };
    let mut note = String::new();
    let need_test = !tested || (tier == Tier::T2 && !tested_t2);
    if need_test {
        let mut result = self_test(rd, tracer, denoiser, &sc, tier);
        if result.is_err() && tier == Tier::T2 {
            note = format!("T2 failed ({}); using T1", result.as_ref().err().cloned().unwrap_or_default());
            tier = Tier::T1;
            force_t1 = true;
            if !tested {
                result = self_test(rd, tracer, denoiser, &sc, tier);
            } else {
                result = Ok(());
            }
        }
        result.map_err(|e| format!("live render self-test: {e}"))?;
        tested = true;
        if tier == Tier::T2 {
            tested_t2 = true;
        }
    }
    let path =
        if degraded_refit { "BVH build (the refit degraded the tree)".to_string() } else { "BVH build".to_string() };
    Ok(SceneBuildReady {
        revision,
        env: env_cfg.clone(),
        scene: Some(sc),
        empty: false,
        tier,
        force_t1,
        tested,
        tested_t2,
        path,
        scene_ms: t0.elapsed().as_secs_f32() * 1e3,
        note,
        env_note,
    })
}

/// One 16 x 16 frame of the tracer and the denoiser of `sc`, submitted and waited for inside error scopes with a bounded timeout.
fn self_test(
    rd: &RenderDevice,
    tracer: &PathTracer,
    denoiser: &Denoiser,
    sc: &PtScene,
    tier: Tier,
) -> Result<(), String> {
    with_error_scopes(rd, || -> Result<(), String> {
        let cam = PtCamera {
            o: [0.0, 0.0, -3.0],
            f: [0.0, 0.0, 1.0],
            r: [1.0, 0.0, 0.0],
            u: [0.0, 1.0, 0.0],
            c: [8.0, 8.0],
            scale: 16.0,
            ortho: false,
            width: 16,
            height: 16,
        };
        let mut t = PtLiveTargets::new(rd, 16, 16)?;
        let dt = DenoiseTargets::new(rd, 16, 16)?;
        let mut enc =
            rd.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("live self-test") });
        let opts = PtOptions { spp: 1, live: true, tile: TILE, ..Default::default() };
        tracer.encode_live(
            &mut enc,
            &mut t,
            &PtLiveFrame { scene: sc, camera: &cam, opts: &opts, tier, sample0: 0, spp: 1, gbuf_index: 0 },
            None,
        )?;
        denoiser.encode(
            rd,
            &mut enc,
            &dt,
            &DenoiseInput { accum: &t.accum, gbuf: [&t.gbuf[0], &t.gbuf[1]] },
            &DenoiseFrame {
                w: 16,
                h: 16,
                spp: 1,
                flags: denoise::FL_RESET | denoise::FL_DENOISE | denoise::FL_EDGE_BYPASS,
                alpha_min: 1.0,
                history_cap: 1.0,
                exposure_ev: 0.0,
                physical_gain: 1.0,
                vignetting: 0.0,
                refine_count: 0,
                cur: &cam,
                prev: &cam,
                parity: 0,
                interacting: false,
            },
            None,
        )?;
        rd.queue.submit([enc.finish()]);
        rd.wait_timeout(Duration::from_secs(15))?;
        Ok(())
    })
    .and_then(|r| r)
}

// ------------------------------------------------------------------------------------------------ headless frames

/// The image of [`render_denoised`].
pub struct DenoisedFrame {
    pub w: u32,
    pub h: u32,
    /// display-encoded premultiplied RGBA, `vec4<f32>` per pixel, row by row from the top left
    pub rgba: Vec<f32>,
    /// wall time of the render, the denoiser and the readback [ms]
    pub ms: f64,
    pub tier: Tier,
}

impl DenoisedFrame {
    /// 8-bit RGBA over the background `bg` (as `PtRender::to_rgba8`).
    pub fn to_rgba8(&self, bg: [u8; 3]) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.rgba.len());
        for p in self.rgba.chunks_exact(4) {
            let a = p[3].clamp(0.0, 1.0);
            for k in 0..3 {
                let v = p[k].clamp(0.0, 1.0) * 255.0 + (1.0 - a) * bg[k] as f32;
                out.push(v.round().clamp(0.0, 255.0) as u8);
            }
            out.push(255);
        }
        out
    }
}

/// Reusable path-tracer and denoiser buffers for headless sequences ([`render_denoised_cached`]).
pub struct DenoisedTargets {
    live: PtLiveTargets,
    dn: DenoiseTargets,
}

/// One frame of `opts.spp` samples per pixel with the a-trous filter of the live renderer (no history: the spatial filter only),
/// headless: submitted, read back and waited for. This is the `enhanced` still preset and the denoiser checks.
/// With `denoise` off the frame is the plain mean of the samples (the unfiltered tracer output), so the two are comparable.
pub fn render_denoised(
    tracer: &PathTracer,
    denoiser: &Denoiser,
    sc: &PtScene,
    cam: &PtCamera,
    opts: &PtOptions,
    denoise: bool,
) -> Result<DenoisedFrame, String> {
    let mut cache = None;
    render_denoised_cached(tracer, denoiser, sc, cam, opts, denoise, &mut cache)
}

/// As [`render_denoised`], reusing `cache` across same-size frames (sequences).
pub fn render_denoised_cached(
    tracer: &PathTracer,
    denoiser: &Denoiser,
    sc: &PtScene,
    cam: &PtCamera,
    opts: &PtOptions,
    denoise: bool,
    cache: &mut Option<DenoisedTargets>,
) -> Result<DenoisedFrame, String> {
    let t0 = Instant::now();
    let rd = &tracer.rd;
    let (w, h) = (cam.width, cam.height);
    let need_alloc = cache.as_ref().is_none_or(|c| c.live.w != w || c.live.h != h);
    if need_alloc {
        let mut live = PtLiveTargets::new(rd, w, h)?;
        let mut dn = DenoiseTargets::new(rd, w, h)?;
        if !live.set_size(w, h) || !dn.set_size(w, h) {
            return Err(format!("denoised render: {w} x {h} pixels do not fit allocated buffers"));
        }
        *cache = Some(DenoisedTargets { live, dn });
    }
    let targets = cache.as_mut().ok_or("denoised render: no targets")?;
    let t = &mut targets.live;
    let dt = &targets.dn;
    let tier = tracer.tier_for(sc, opts.tier);
    let spp = opts.spp.max(1);
    let mut flags = denoise::FL_RESET | denoise::FL_EDGE_BYPASS;
    match opts.mode {
        ColorMode::Cinematic => flags |= denoise::FL_CINEMATIC,
        ColorMode::PhysicalSensor => {
            flags |= denoise::FL_PHYSICAL;
            if opts.phys_cam.sensor_noise {
                flags |= denoise::FL_SENSOR_NOISE;
            }
        }
        _ => {}
    }
    if sc.has_scattering_volume() || !denoise {
        flags |= denoise::FL_RAW;
    } else {
        flags |= denoise::FL_DENOISE;
    }
    let mut enc = rd.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("denoised still") });
    tracer.encode_live(
        &mut enc,
        t,
        &PtLiveFrame { scene: sc, camera: cam, opts, tier, sample0: 0, spp, gbuf_index: 0 },
        None,
    )?;
    denoiser.encode(
        rd,
        &mut enc,
        dt,
        &DenoiseInput { accum: &t.accum, gbuf: [&t.gbuf[0], &t.gbuf[1]] },
        &DenoiseFrame {
            w,
            h,
            spp,
            flags,
            alpha_min: 1.0,
            history_cap: 1.0,
            exposure_ev: opts.exposure_ev,
            physical_gain: opts.phys_cam.exposure_gain(),
            vignetting: opts.phys_cam.vignetting,
            refine_count: 0,
            cur: cam,
            prev: cam,
            parity: 0,
            interacting: false,
        },
        None,
    )?;
    rd.queue.submit([enc.finish()]);
    let bytes = super::util::read_buffer(rd, &dt.result, 16 * w as u64 * h as u64)?;
    let errors = rd.take_errors();
    if !errors.is_empty() {
        return Err(format!("device errors during the denoised render: {}", errors.join("; ")));
    }
    let rgba: Vec<f32> = bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    Ok(DenoisedFrame { w, h, rgba, ms: t0.elapsed().as_secs_f64() * 1e3, tier })
}
