//! The path tracer: a megakernel integrator (`shaders/pt_*.wgsl`) on the headless device of [`super::device`], with two tracing
//! tiers. T1 traverses a BVH in the compute shader; T2 (hardware ray queries, [`super::pt_rq`]) is used automatically when the
//! device has them and falls back to T1 on any device or validation error. The two tiers differ only in `intersect` and `occluded`
//! (`pt_trace_bvh.wgsl`, `pt_trace_rq.wgsl`). The scene side (materials, lights, tables, BVH build) is [`super::pt_scene`].
//!
//! One path per pixel and dispatch, the image is a progressive f32 sum over samples. The random numbers depend on
//! (pixel, sample, dimension, seed) only, so the image does not depend on the tile size, and each pixel is written by one
//! invocation: two runs on one adapter are bit-identical. A dispatch covers one screen tile; the tile size is chosen from the
//! measured time of the dispatches so that none of them takes much longer than [`PtOptions::target_dispatch_ms`].

use super::accel::BuildQuality;
use super::accel::RenderSpace;
use super::device::RenderDevice;
use super::project::Cam;
use super::pt_rq::{RqPipes, RqScene};
use super::pt_scene::{
    self, DataLayout, HdriCdf, LightDerived, MaterialKind, NONE, PtBuildStats, PtCpu, PtGeometry, PtLighting,
    assemble_data, cmap_lut, comp_tables, linear_to_srgb,
};
use super::util::{buffer_empty, buffer_with, float_texture_entry, read_buffer, with_error_scopes};
use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

const SRC_COMMON: &str = include_str!("shaders/pt_common.wgsl");
const SRC_GEOM: &str = include_str!("shaders/pt_geom.wgsl");
const SRC_TRACE_BVH: &str = include_str!("shaders/pt_trace_bvh.wgsl");
const SRC_TRACE_RQ: &str = include_str!("shaders/pt_trace_rq.wgsl");
const SRC_SHADING: [&str; 6] = [
    include_str!("shaders/pt_surface.wgsl"),
    include_str!("shaders/pt_bsdf.wgsl"),
    include_str!("shaders/pt_light.wgsl"),
    include_str!("shaders/vol_track.wgsl"),
    include_str!("shaders/pt_spectral.wgsl"),
    include_str!("shaders/pt_main.wgsl"),
];

/// The source of the shader module of a tier: `None` is T1 (BVH traversal), `Some(procedural)` is T2 with the spheres and
/// capsules as procedural box geometry (`true`) or on the BVH (`false`). `spectral` specializes `SPEC_ON` at compile time so
/// RGB pipelines dead-code-eliminate spectral math and arrays. The files are concatenated (WGSL has no import).
pub(super) fn shader_source(rq: Option<bool>, spectral: bool) -> String {
    let mut parts: Vec<Cow<str>> = vec![];
    if rq.is_some() {
        parts.push(Cow::Borrowed("enable wgpu_ray_query;"));
    }
    parts.push(Cow::Borrowed(if spectral {
        "const SPEC_ON: bool = true;"
    } else {
        "const SPEC_ON: bool = false;"
    }));
    parts.push(Cow::Borrowed(SRC_COMMON));
    parts.push(Cow::Borrowed(SRC_GEOM));
    parts.push(match rq {
        None => Cow::Borrowed(SRC_TRACE_BVH),
        Some(procedural) => {
            Cow::Owned(SRC_TRACE_RQ.replace("/*PROCEDURAL*/true", if procedural { "true" } else { "false" }))
        }
    });
    parts.extend(SRC_SHADING.iter().map(|f| Cow::Borrowed(*f)));
    parts.join("\n")
}

/// Largest data-faithful shading factor: above it the colormap color is off by more than 2 delta-E.
pub const S_MAX: f32 = 1.069;
/// Roulette starts at this path depth.
const RR_DEPTH: u32 = 2;

/// How the result is turned into pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColorMode {
    /// Colormapped surfaces: the colormap per hit, Lambert only, achromatic shading normalized to 1 for the best-lit face;
    /// identity tone curve and sRGB encoding.
    DataFaithful,
    /// As `DataFaithful` with the shading factor fixed at 1: the legend color on every face.
    DataFlat,
    /// AgX view transform with an exposure; the colors are not calibrated to the legend.
    Cinematic,
    /// Physically based ISO 12232:2019 sensor calibration over absolute radiometric `[W/(m²·sr)]` values.
    /// Bypasses `E_ref` normalization and AgX so highlights physically saturate to 1.0 and vacuum shadows crush to 0.0.
    PhysicalSensor,
}

impl ColorMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "data" | "data_faithful" | "data-faithful" => Ok(ColorMode::DataFaithful),
            "flat" | "data_flat" | "data-flat" => Ok(ColorMode::DataFlat),
            "cinematic" | "agx" => Ok(ColorMode::Cinematic),
            "physical" | "physical_sensor" | "physical-sensor" | "sensor" | "pbr" => Ok(ColorMode::PhysicalSensor),
            _ => Err(format!("unknown color mode '{s}' (data, flat, cinematic or physical)")),
        }
    }
}

/// Broadband solar luminous efficacy [lm/W] used to convert radiometric `W/(m²·sr)` to photometric `cd/m²`
/// under ISO 12232:2019 exposure calibration (ASTM E490 AM0 reference).
pub const K_RAD_TO_LUM: f32 = 93.0;

/// Physical camera exposure & sensor settings (ISO 12232:2019 saturation-based speed calibration).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PhysicalCameraSettings {
    /// Lens f-number $N$ (e.g. `8.0` for `f/8`).
    pub aperture_f_stop: f32,
    /// Shutter exposure time [s] (e.g. `1.0 / 250.0`).
    pub shutter_s: f32,
    /// ISO film / sensor sensitivity speed (e.g. `100.0`).
    pub iso: f32,
    /// Lens focal length [mm] on `sensor_width_mm` (default `35.0`).
    pub focal_length_mm: f32,
    /// Full-frame horizontal sensor width [mm] (default `36.0`).
    pub sensor_width_mm: f32,
    /// Lens optical transmittance $T \in (0, 1]$ (default `0.90`).
    pub lens_transmittance: f32,
    /// Optical $\cos^4\theta$ vignetting strength in `[0, 1]` (default `0.35`).
    pub vignetting: f32,
    /// Optional focus distance [m] (`None`: hyperfocal / pinhole).
    pub focus_dist_m: Option<f32>,
    /// Apply shot + read sensor noise model in `ColorMode::PhysicalSensor`.
    pub sensor_noise: bool,
    /// Render the camera exposure badge pill (e.g. `"35 mm | f/8 | 1/250 s | ISO 100"`) in exported frames.
    pub show_hud: bool,
}

impl Default for PhysicalCameraSettings {
    fn default() -> Self {
        PhysicalCameraSettings {
            aperture_f_stop: 8.0,
            shutter_s: 1.0 / 250.0,
            iso: 100.0,
            focal_length_mm: 35.0,
            sensor_width_mm: 36.0,
            lens_transmittance: 0.90,
            vignetting: 0.35,
            focus_dist_m: None,
            sensor_noise: false,
            show_hud: true,
        }
    }
}

impl PhysicalCameraSettings {
    /// Daylight / lunar vacuum solar calibration (`f/8 | 1/250 s | ISO 100`, 1361 W/m² AM0 reference).
    pub const fn solar_daylight() -> Self {
        PhysicalCameraSettings {
            aperture_f_stop: 8.0,
            shutter_s: 1.0 / 250.0,
            iso: 100.0,
            focal_length_mm: 35.0,
            sensor_width_mm: 36.0,
            lens_transmittance: 0.90,
            vignetting: 0.35,
            focus_dist_m: None,
            sensor_noise: false,
            show_hud: true,
        }
    }

    /// Studio / indoor calibration (`f/2 | 1/60 s | ISO 400`, exposure gain ~1.41) for normalized
    /// default / studio / HDRI lighting environments.
    pub const fn studio_indoor() -> Self {
        PhysicalCameraSettings {
            aperture_f_stop: 2.0,
            shutter_s: 1.0 / 60.0,
            iso: 400.0,
            focal_length_mm: 35.0,
            sensor_width_mm: 36.0,
            lens_transmittance: 0.90,
            vignetting: 0.35,
            focus_dist_m: None,
            sensor_noise: false,
            show_hud: true,
        }
    }

    /// Pinhole focal length [px] for an image of width `width_px` pixels given `focal_length_mm`
    /// and `sensor_width_mm`.
    pub fn focal_px(&self, width_px: f32) -> f32 {
        let fl = if self.focal_length_mm.is_finite() { self.focal_length_mm.clamp(8.0, 400.0) } else { 35.0 };
        let sw = if self.sensor_width_mm.is_finite() { self.sensor_width_mm.max(1.0) } else { 36.0 };
        (width_px * (fl / sw)).max(1.0)
    }

    /// True when aperture, shutter, and ISO match [`Self::solar_daylight`].
    pub fn is_solar_daylight(&self) -> bool {
        (self.aperture_f_stop - 8.0).abs() < 0.05
            && (self.shutter_s - 1.0 / 250.0).abs() < 1.0e-4
            && (self.iso - 100.0).abs() < 1.0
    }

    /// True when aperture, shutter, and ISO match [`Self::studio_indoor`].
    pub fn is_studio_indoor(&self) -> bool {
        (self.aperture_f_stop - 2.0).abs() < 0.05
            && (self.shutter_s - 1.0 / 60.0).abs() < 1.0e-3
            && (self.iso - 400.0).abs() < 1.0
    }

    /// Linear radiometric-to-display gain according to ISO 12232:2019:
    /// `K_rad_to_lum * (pi / 4 / 78.0) * (shutter_s * iso / aperture^2) * lens_transmittance`.
    pub fn exposure_gain(&self) -> f32 {
        let n = self.aperture_f_stop.max(0.5);
        let t = self.shutter_s.max(1.0e-6);
        let iso = self.iso.max(1.0);
        let trans = self.lens_transmittance.clamp(0.05, 1.0);
        K_RAD_TO_LUM * (std::f32::consts::FRAC_PI_4 / 78.0) * t * iso / (n * n) * trans
    }

    /// Compact exposure badge text (e.g. `"35 mm | f/8 | 1/250 s | ISO 100"`).
    pub fn hud_label(&self) -> String {
        let fl = if self.focal_length_mm.is_finite() { self.focal_length_mm.clamp(8.0, 400.0) } else { 35.0 };
        let f_str = if (self.aperture_f_stop - self.aperture_f_stop.round()).abs() < 0.05 {
            format!("f/{:.0}", self.aperture_f_stop.round())
        } else {
            format!("f/{:.1}", self.aperture_f_stop)
        };
        let t = self.shutter_s.max(1.0e-6);
        let s_str = if t < 0.5 {
            let denom = (1.0 / t).round() as u32;
            format!("1/{denom} s")
        } else {
            format!("{t:.1} s")
        };
        format!("{fl:.0} mm | {f_str} | {s_str} | ISO {:.0}", self.iso.round())
    }
}

/// A tracing tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Tier {
    /// Compute-shader BVH traversal.
    T1,
    /// Hardware ray queries.
    T2,
}

impl Tier {
    pub fn label(self) -> &'static str {
        match self {
            Tier::T1 => "T1",
            Tier::T2 => "T2",
        }
    }
}

/// Which tier a render asks for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TierChoice {
    /// T2 when the device and the scene have it, else T1; T2 falls back to T1 on any device or validation error.
    #[default]
    Auto,
    /// T1 only.
    T1,
    /// T2 only: an error when it is not available or fails (the tier checks).
    T2,
}

/// Error message returned by [`PathTracer::render`] when stopped mid-frame via [`PtOptions::cancel`].
pub const CANCELLED: &str = "render cancelled";

/// Options of one render.
#[derive(Clone, Debug)]
pub struct PtOptions {
    /// samples per pixel
    pub spp: u32,
    /// number of path vertices that receive direct light (1: direct light only)
    pub max_depth: u32,
    pub seed: u32,
    pub mode: ColorMode,
    /// exposure of the cinematic mode [EV]
    pub exposure_ev: f32,
    /// enable 4-wavelength hero spectral transport across 380–780 nm (`FLAG_SPECTRAL`)
    pub spectral: bool,
    /// physical camera exposure settings used when `mode == ColorMode::PhysicalSensor`
    pub phys_cam: PhysicalCameraSettings,
    /// starting tile edge [px]
    pub tile: u32,
    /// the tile shrinks while a dispatch takes longer [ms]
    pub target_dispatch_ms: f64,
    /// stop adding samples after this time [ms] (at least one sample is always rendered; the image then depends on the speed)
    pub time_budget_ms: Option<f64>,
    /// random pixel offsets (off: rays through the pixel centers, for the analytic tests)
    pub jitter: bool,
    /// multiple-scattering compensation of the GGX lobes (off: for the furnace comparison with the uncompensated lobe)
    pub compensation: bool,
    /// tracing tier ([`TierChoice::Auto`]: the best the device has)
    pub tier: TierChoice,
    /// live render: the first sample of a frame writes the G-buffer of the first hit (see [`PathTracer::encode_live`])
    pub live: bool,
    /// the sun is tested for occlusion (off: unshadowed direct light)
    pub shadows: bool,
    /// the environment light is tested for occlusion (off: unoccluded ambient light)
    pub ao: bool,
    /// optional cancellation flag polled between tile dispatches and samples to stop a frame mid-render
    pub cancel: Option<Arc<AtomicBool>>,
}

impl Default for PtOptions {
    fn default() -> Self {
        PtOptions {
            spp: 16,
            max_depth: 6,
            seed: 1,
            mode: ColorMode::DataFaithful,
            exposure_ev: 0.0,
            spectral: false,
            phys_cam: PhysicalCameraSettings::default(),
            tile: 256,
            target_dispatch_ms: 15.0,
            time_budget_ms: None,
            jitter: true,
            compensation: true,
            tier: TierChoice::Auto,
            live: false,
            shadows: true,
            ao: true,
            cancel: None,
        }
    }
}

/// A camera in render space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PtCamera {
    pub o: [f32; 3],
    pub f: [f32; 3],
    pub r: [f32; 3],
    pub u: [f32; 3],
    /// view axis in the image [px]
    pub c: [f32; 2],
    /// focal length [px] (perspective) or pixels per render unit (orthographic)
    pub scale: f32,
    pub ortho: bool,
    pub width: u32,
    pub height: u32,
}

impl PtCamera {
    /// The camera of the viewer for an image of `width` x `height` pixels (one point per pixel).
    pub fn from_cam(cam: &Cam, space: &RenderSpace, width: u32, height: u32) -> Self {
        let v = |a: [f64; 3]| [a[0] as f32, a[1] as f32, a[2] as f32];
        let eye = [
            (cam.eye[0] - space.center[0]) / space.radius,
            (cam.eye[1] - space.center[1]) / space.radius,
            (cam.eye[2] - space.center[2]) / space.radius,
        ];
        PtCamera {
            o: v(eye),
            f: v(cam.f),
            r: v(cam.r),
            u: v(cam.u),
            c: [cam.c.x, cam.c.y],
            scale: if cam.ortho { (cam.ortho_scale * space.radius) as f32 } else { cam.focal as f32 },
            ortho: cam.ortho,
            width,
            height,
        }
    }
}

// ------------------------------------------------------------------------------------------------ GPU records

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FrameGpu {
    cam_o: [f32; 4],
    cam_f: [f32; 4],
    cam_r: [f32; 4],
    cam_u: [f32; 4],
    cam_c: [f32; 4],
    sun_dir: [f32; 4],
    sun_rad: [f32; 4],
    env: [f32; 4],
    light: [f32; 4],
    img: [u32; 4],
    cfg: [u32; 4],
    roots: [u32; 4],
    roots2: [u32; 4],
    offs0: [u32; 4],
    offs1: [u32; 4],
    env_dims: [u32; 4],
    /// x: ground (0 none, 1 plane, 2 shadow catcher), y: height of the ground (render space), z: ground albedo, w: luminance
    /// irradiance of the unoccluded ground (the catcher's reference)
    stage: [f32; 4],
    /// x: render-space radius [m per render unit], y: 1 when camera rays that miss show the environment
    stage2: [f32; 4],
    /// x: offset of the texture records in `data` (NONE: none), y: texture layers
    texp: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TileGpu {
    rect: [u32; 4],
    smp: [u32; 4],
}

pub(super) const FRAME_SIZE: u64 = std::mem::size_of::<FrameGpu>() as u64;
pub(super) const TILE_SIZE: u64 = std::mem::size_of::<TileGpu>() as u64;
const SLOT: u64 = 256; // >= min_uniform_buffer_offset_alignment on every adapter wgpu supports
const FLAG_DATA_FAITHFUL: u32 = 1;
const FLAG_FLAT: u32 = 2;
const FLAG_NO_JITTER: u32 = 4;
const FLAG_NO_COMP: u32 = 8;
const FLAG_TRANSPARENT: u32 = 16;
const FLAG_LIVE: u32 = 32;
const FLAG_NO_SHADOW: u32 = 64;
const FLAG_NO_AO: u32 = 128;
const FLAG_TRANSMISSIVE: u32 = 256;
const FLAG_SPECTRAL: u32 = 512;

const _: () = assert!(FRAME_SIZE == 304);

/// A scene on the GPU.
pub struct PtScene {
    pub cpu: PtCpu,
    pub lighting: PtLighting,
    pub light: LightDerived,
    layout: DataLayout,
    env_dims: [u32; 2],
    nodes: wgpu::Buffer,
    tris: wgpu::Buffer,
    vattr: wgpu::Buffer,
    prims: wgpu::Buffer,
    data: wgpu::Buffer,
    /// the participating medium (bindings 11 to 13; a 1-cell dummy without a volume)
    vol: super::volume::VolumeBinding,
    /// the texture layers of the materials (bindings 14 and 15; one white 1 x 1 layer without)
    tex: TexArray,
    pub upload_ms: f64,
    /// hardware acceleration structures (T2); `None` when the device has no ray queries or the build failed
    pub(super) rq: Option<RqScene>,
    /// why `rq` is `None` on a device that has ray queries
    pub rq_error: Option<String>,
    /// the buffers moved by a refit and the acceleration structures of T2 are not rebuilt yet ([`PtScene::record_updates`])
    rq_dirty: bool,
    /// latched ground height [render space] computed on full build/reset so vibrating animation parts never bounce the floor
    ground_z: f32,
    /// what a later frame must match to be a refit of this scene
    sig: SceneSig,
}

/// What decides whether a new frame of a model can be a refit of an uploaded scene.
struct SceneSig {
    materials: Vec<pt_scene::PtMaterial>,
    lut: Vec<[f32; 3]>,
    volume: bool,
    volume_scattering: bool,
    hdri: Option<Arc<pt_scene::HdriMap>>,
    textures: Vec<Arc<pt_scene::TexImage>>,
    /// floats of the texture records
    tex_rec: usize,
}

impl SceneSig {
    fn of(geom: &PtGeometry, lighting: &PtLighting) -> SceneSig {
        SceneSig {
            materials: geom.materials.clone(),
            lut: cmap_lut(geom.cmap),
            volume: geom.volume.is_some(),
            volume_scattering: geom.volume.as_ref().is_some_and(|v| v.albedo > 0.0),
            hdri: match &lighting.env {
                pt_scene::Environment::Hdri(m) => Some(m.clone()),
                _ => None,
            },
            textures: geom.textures.clone(),
            tex_rec: geom.tex_record_count() * pt_scene::TEX_REC,
        }
    }

    fn same_as(&self, o: &SceneSig) -> bool {
        let hdri = match (&self.hdri, &o.hdri) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        };
        let textures = self.textures.len() == o.textures.len()
            && self.textures.iter().zip(&o.textures).all(|(a, b)| Arc::ptr_eq(a, b));
        !self.volume
            && !o.volume
            && hdri
            && textures
            && self.tex_rec == o.tex_rec
            && self.materials == o.materials
            && self.lut == o.lut
    }
}

/// Outcome of [`PathTracer::try_refit`] (fast in-place BVH refit without rebuilding the scene).
#[derive(Clone, Copy, Debug)]
pub enum RefitAttempt {
    /// The trees were refitted in place and GPU buffers rewritten (call [`PtScene::record_updates`] for T2).
    Refit(pt_scene::RefitStats),
    /// The primitive counts matched, but the refit degraded BVH quality and a full rebuild is required.
    Degraded,
    /// The scene signature or primitive counts changed and a full rebuild is required.
    Incompatible,
}

/// What [`PathTracer::update_scene`] did.
#[derive(Clone, Copy, Debug)]
pub enum SceneUpdate {
    /// the trees were refitted to the new positions (render space and history stay valid)
    Refit(pt_scene::RefitStats),
    /// a new scene was built (other primitives, materials or lights, or a degraded refit); the render space may differ
    Rebuilt { degraded_refit: bool },
}

/// The texture layers of a scene on the GPU: one `Rgba8Unorm` 2D array (every layer the size of the largest texture, smaller
/// ones resampled up; no mipmaps, level 0 is sampled bilinearly with repeat), and its sampler.
struct TexArray {
    _texture: wgpu::Texture,
    view: wgpu::TextureView,
    sampler: wgpu::Sampler,
    layers: u32,
    /// GPU bytes of the layers
    bytes: u64,
}

impl TexArray {
    fn new(rd: &RenderDevice, textures: &[Arc<pt_scene::TexImage>]) -> TexArray {
        let size = textures.iter().map(|t| t.size).max().unwrap_or(1).max(1);
        let layers = (textures.len() as u32).max(1);
        let extent = wgpu::Extent3d { width: size, height: size, depth_or_array_layers: layers };
        let texture = rd.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("pt textures"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let mut bytes = vec![255u8; (size * size * 4) as usize * layers as usize];
        let layer = (size * size * 4) as usize;
        for (i, t) in textures.iter().enumerate() {
            bytes[i * layer..(i + 1) * layer].copy_from_slice(&t.resampled(size));
        }
        rd.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &bytes,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4 * size), rows_per_image: Some(size) },
            extent,
        );
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let sampler = rd.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("pt textures"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        TexArray { _texture: texture, view, sampler, layers: textures.len() as u32, bytes: bytes.len() as u64 }
    }
}

impl PtScene {
    /// GPU bytes of the texture layers (one 1 x 1 layer without textures).
    pub fn texture_bytes(&self) -> u64 {
        self.tex.bytes
    }
    /// Whether T2 can render this scene.
    pub fn has_rq(&self) -> bool {
        self.rq.is_some()
    }
    /// Time to build the acceleration structures [ms] (0 without).
    pub fn rq_build_ms(&self) -> f64 {
        self.rq.as_ref().map_or(0.0, |r| r.build_ms)
    }
    pub fn stats(&self) -> &PtBuildStats {
        &self.cpu.stats
    }
    pub fn space(&self) -> RenderSpace {
        self.cpu.space
    }
    /// The scene has a participating medium.
    pub fn has_volume(&self) -> bool {
        self.sig.volume
    }
    /// The scene has a single-scattering participating medium (albedo > 0).
    pub fn has_scattering_volume(&self) -> bool {
        self.sig.volume_scattering
    }
    /// Records the rebuild of the T2 acceleration structures after [`PathTracer::update_scene`] refitted the scene (nothing without T2
    /// or without a refit since the last call). Not submitted: the caller's submission carries it.
    pub fn record_updates(&mut self, rd: &RenderDevice, enc: &mut wgpu::CommandEncoder) {
        if self.rq_dirty {
            if let Some(rq) = &self.rq {
                rq.record_update(rd, enc, &self.cpu);
            }
            self.rq_dirty = false;
        }
    }
}

/// Counters and timings of a render.
#[derive(Clone, Debug, Default, Serialize)]
pub struct PtStats {
    pub rays: u64,
    pub samples: u64,
    /// NaN / Inf samples replaced by black
    pub bad_samples: u32,
    /// samples whose data-faithful shading factor exceeded `S_MAX`
    pub clipped_samples: u32,
    pub spp: u32,
    /// GPU time of all dispatches, submit to completion [ms]
    pub gpu_ms: f64,
    pub ms_per_spp_median: f64,
    pub mrays_per_s: f64,
    /// tile edge at the end of the render [px]
    pub tile: u32,
    pub tile_changes: u32,
    /// mean per-tile time of the probe pass [ms]
    pub max_dispatch_ms: f64,
    pub dispatches: u64,
    pub tiles_per_pass: u32,
    pub device_errors: Vec<String>,
    /// tracing tier that made the image ("T1" or "T2")
    pub tier: &'static str,
    /// why T2 was not used or was abandoned (null when it was used, or when the device has no ray queries and none was asked)
    pub tier_note: Option<String>,
}

/// Result of [`PathTracer::render`]: the f32 sums per pixel (`rgb` = sum over the samples, `a` = samples whose camera ray hit
/// geometry) and the counters.
pub struct PtRender {
    pub width: u32,
    pub height: u32,
    pub accum: Vec<f32>,
    pub spp: u32,
    pub stats: PtStats,
}

/// One closest-hit result of [`PathTracer::trace_rays`].
#[derive(Clone, Copy, Debug)]
pub struct RayHit {
    pub t: f32,
    /// 0 triangle, 1 sphere, 2 capsule, `NONE` for a miss
    pub kind: u32,
    /// primitive slot in leaf order
    pub slot: u32,
    pub b: [f32; 3],
}

/// Buffers of the live renders of one image size: nothing in them is read back.
pub struct PtLiveTargets {
    pub w: u32,
    pub h: u32,
    /// per pixel `vec4<f32>`: rgb sum of the samples of the frame, number of samples whose camera ray hit a surface
    pub accum: wgpu::Buffer,
    /// two G-buffers (this frame and the last one alternate), four `vec4<f32>` per pixel (see [`PathTracer::encode_live`])
    pub gbuf: [wgpu::Buffer; 2],
    counters: wgpu::Buffer,
    frame: wgpu::Buffer,
    tiles: wgpu::Buffer,
    tile_slots: u32,
    /// pixels the buffers hold ([`set_size`](Self::set_size) may use any image up to this many pixels)
    cap_px: u64,
}

impl PtLiveTargets {
    /// Uses the buffers for an image of `w` x `h` pixels (at most the pixels they were created for): the image size of an adaptive
    /// resolution without new buffers. The contents are not valid afterwards (the caller resets its history). False when it does not fit.
    pub fn set_size(&mut self, w: u32, h: u32) -> bool {
        let (w, h) = (w.max(1), h.max(1));
        if w as u64 * h as u64 > self.cap_px {
            return false;
        }
        self.w = w;
        self.h = h;
        true
    }

    /// Buffers for images of `w` x `h` pixels; Err when one exceeds the storage binding limit of the device.
    pub fn new(rd: &RenderDevice, w: u32, h: u32) -> Result<Self, String> {
        let (w, h) = (w.max(1), h.max(1));
        let px = w as u64 * h as u64;
        let max = rd.caps.limits.max_storage_buffer_binding_size.min(rd.caps.limits.max_buffer_size);
        if 64 * px > max {
            return Err(format!(
                "live render: the G-buffer of {w} x {h} pixels ({} B) is larger than the storage binding limit of {max} B",
                64 * px
            ));
        }
        let rw = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        Ok(PtLiveTargets {
            w,
            h,
            accum: buffer_empty(rd, "pt live accum", rw, 16 * px),
            gbuf: [buffer_empty(rd, "pt live gbuf 0", rw, 64 * px), buffer_empty(rd, "pt live gbuf 1", rw, 64 * px)],
            counters: buffer_empty(rd, "pt live counters", rw, 16),
            frame: buffer_empty(
                rd,
                "pt live frame",
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                FRAME_SIZE,
            ),
            tiles: buffer_empty(
                rd,
                "pt live tiles",
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                64 * SLOT,
            ),
            tile_slots: 64,
            cap_px: px,
        })
    }
}

/// One frame of [`PathTracer::encode_live`].
pub struct PtLiveFrame<'a> {
    pub scene: &'a PtScene,
    /// the camera of the frame, in render space, `width` x `height` of the targets
    pub camera: &'a PtCamera,
    pub opts: &'a PtOptions,
    pub tier: Tier,
    /// index of the first sample of the frame (the random numbers depend on it)
    pub sample0: u32,
    /// samples per pixel of the frame
    pub spp: u32,
    /// which of the two G-buffers receives the first hit of this frame
    pub gbuf_index: usize,
}

pub struct PathTracer {
    pub rd: Arc<RenderDevice>,
    bgl: wgpu::BindGroupLayout,
    layout: wgpu::PipelineLayout,
    module: wgpu::ShaderModule,
    pt_pipe_rgb: wgpu::ComputePipeline,
    /// Spectral (`SPEC_ON = true`) T1 `pt_main` pipeline, compiled lazily on first spectral render.
    pt_pipe_spec: OnceLock<Result<wgpu::ComputePipeline, String>>,
    /// Diagnostic `trace_main` pipeline, compiled lazily on first `trace_rays` / `occluded_rays` call.
    trace_pipe: OnceLock<Result<wgpu::ComputePipeline, String>>,
    pub compile_ms: f64,
    /// Whether the device and overrides allow compiling T2 ray-query pipelines on demand.
    rq_eligible: bool,
    /// Placement of spheres and capsules if T2 pipelines are compiled.
    rq_procedural: bool,
    /// Why T2 is disabled before any compilation attempt (`None` when `rq_eligible`).
    rq_disabled_reason: Option<String>,
    /// Tier T2 pipelines, compiled lazily when a scene qualifies for T2 (`n_tri >= T2_MIN_TRIANGLES`) or T2 is explicitly requested.
    rq: OnceLock<Result<RqPipes, String>>,
    /// Set after a device or validation error in a T2 render: later renders use T1.
    rq_failed: AtomicBool,
}

/// The process-wide path tracer (one device, pipelines compiled once). A failed creation is not remembered (the next call tries
/// again), and a tracer whose device was lost (driver reset, watchdog) is replaced by a new one.
pub fn shared() -> Result<Arc<PathTracer>, String> {
    static PT: Mutex<Option<Arc<PathTracer>>> = Mutex::new(None);
    // a thread that panicked while creating the tracer leaves the lock poisoned: take it over and build a new tracer
    let mut slot = PT.lock().unwrap_or_else(|p| {
        PT.clear_poison();
        let mut g = p.into_inner();
        *g = None;
        g
    });
    if let Some(pt) = slot.as_ref()
        && pt.rd.lost().is_none()
    {
        return Ok(pt.clone());
    }
    let rd = super::device::shared_device().map_err(|e| e.to_string())?;
    let pt = Arc::new(PathTracer::new(rd)?);
    *slot = Some(pt.clone());
    Ok(pt)
}

/// Serializes the headless jobs on the shared device ([`shared`]): a still or export frame, a material preview. The device's error
/// list (`RenderDevice::take_errors`) and `wait` are device-wide, so two jobs at once could take each other's validation errors.
/// Hold the guard from the scene upload to the read-back. Not reentrant; a poisoned lock is taken over.
pub fn job_lock() -> std::sync::MutexGuard<'static, ()> {
    static JOB: Mutex<()> = Mutex::new(());
    JOB.lock().unwrap_or_else(|p| {
        JOB.clear_poison();
        p.into_inner()
    })
}

pub(super) fn entry(
    binding: u32,
    ty: wgpu::BufferBindingType,
    dynamic: bool,
    min: Option<u64>,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: dynamic,
            min_binding_size: min.and_then(std::num::NonZeroU64::new),
        },
        count: None,
    }
}

fn mulc(m: [[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    // column-major: m[i] is column i
    [0, 1, 2].map(|k| m[0][k] * v[0] + m[1][k] * v[1] + m[2][k] * v[2])
}

/// AgX view transform (Sobotka's AgX, in the minimal polynomial fit of "Minimal AgX" by Benjamin Wrensch, MIT License,
/// Copyright (c) 2024 Missing Deadlines (Benjamin Wrensch), see THIRD_PARTY_NOTICES.md; Rec. 2020 variant): linear sRGB with the
/// exposure applied in, display-encoded sRGB out. The inset / outset matrices, the EV bounds and the sixth-order contrast
/// polynomial below are that fit.
pub fn agx(lin: [f32; 3], exposure: f32) -> [f32; 3] {
    const SRGB_TO_2020: [[f32; 3]; 3] = [
        [0.627_403_9, 0.069_097_29, 0.016_391_44],
        [0.329_283_04, 0.919_540_4, 0.088_013_31],
        [0.043_313_07, 0.011_362_316, 0.895_595_25],
    ];
    const R2020_TO_SRGB: [[f32; 3]; 3] = [
        [1.660_491, -0.124_550_47, -0.018_150_763],
        [-0.587_641_1, 1.132_899_9, -0.100_578_9],
        [-0.072_849_86, -0.008_349_423, 1.118_729_7],
    ];
    const INSET: [[f32; 3]; 3] = [
        [0.856_627_15, 0.137_318_97, 0.111_898_21],
        [0.095_121_24, 0.761_241_97, 0.076_799_42],
        [0.048_251_606, 0.101_439_04, 0.811_302_4],
    ];
    const OUTSET: [[f32; 3]; 3] = [
        [1.127_100_6, -0.141_329_77, -0.141_329_77],
        [-0.110_606_64, 1.157_823_7, -0.110_606_64],
        [-0.016_493_94, -0.016_493_94, 1.251_936_4],
    ];
    let (min_ev, max_ev) = (-12.47393f32, 4.026_069f32);
    let c = mulc(INSET, mulc(SRGB_TO_2020, lin.map(|x| x * exposure)));
    let c = c.map(|x| ((x.max(1e-10).log2() - min_ev) / (max_ev - min_ev)).clamp(0.0, 1.0));
    let contrast = |x: f32| {
        let (x2, x4) = (x * x, x * x * x * x);
        15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232
    };
    let c = mulc(OUTSET, c.map(contrast)).map(|x| x.max(0.0).powf(2.2));
    mulc(R2020_TO_SRGB, c).map(linear_to_srgb)
}

/// Fewest triangles for which [`TierChoice::Auto`] traces with T2.
pub const T2_MIN_TRIANGLES: usize = 10_000;

impl PathTracer {
    /// A path tracer on `rd`: the T1 pipelines, and the T2 pipelines when the device has ray queries. The spheres and capsules stay
    /// on the T1 BVH by default (`OMP_RENDER_RQ_PROCEDURAL=1` puts them in procedural box geometry instead: on Apple M4 Max it traced
    /// 1176 spheres 2.4 times slower than T1, the BVH placement 1.4 times). T2 failing to build is not an error: the tracer then
    /// renders with T1 and `rq_error` says why.
    pub fn new(rd: Arc<RenderDevice>) -> Result<Self, String> {
        let procedural = std::env::var("OMP_RENDER_RQ_PROCEDURAL")
            .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"));
        Self::with_procedural(rd, procedural)
    }

    /// As [`new`](Self::new) with the placement of the spheres and capsules in T2 chosen by the caller.
    ///
    /// Only compiles the T1 `pt_main` integrator up front; `trace_main` and the T2 ray-query pipelines
    /// (`RqPipes`) are compiled lazily on demand so interactive startup stays fast and small scenes
    /// avoid compiling an unused 3,358-line ray-query shader module.
    pub fn with_procedural(rd: Arc<RenderDevice>, procedural: bool) -> Result<Self, String> {
        let t0 = Instant::now();
        let rd_only = wgpu::BufferBindingType::Storage { read_only: true };
        let rw = wgpu::BufferBindingType::Storage { read_only: false };
        let bgl = rd.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pt bgl"),
            entries: &Self::layout_entries(rd_only, rw),
        });
        let layout = rd.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pt layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let source = shader_source(None, false);
        let (module, pt_pipe_rgb) = with_error_scopes(&rd, || {
            let module = rd.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("pt"),
                source: wgpu::ShaderSource::Wgsl(Cow::Owned(source)),
            });
            let pt_pipe_rgb = rd.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("pt_main"),
                layout: Some(&layout),
                module: &module,
                entry_point: Some("pt_main"),
                compilation_options: Default::default(),
                cache: None,
            });
            (module, pt_pipe_rgb)
        })
        .map_err(|e| format!("pt_*.wgsl: {e}"))?;
        let rq_eligible = rd.request.ray_queries && !rd.caps.overrides.no_rq;
        let rq_disabled_reason = if rq_eligible {
            None
        } else if rd.caps.overrides.no_rq {
            Some("OMP_RENDER_NO_RQ=1: ray queries are not used".to_string())
        } else if !rd.caps.features.ray_query {
            Some(format!("the adapter does not report EXPERIMENTAL_RAY_QUERY ({})", rd.caps.adapter.backend))
        } else {
            Some("the device was created without ray queries".to_string())
        };
        Ok(PathTracer {
            rd,
            bgl,
            layout,
            module,
            pt_pipe_rgb,
            pt_pipe_spec: OnceLock::new(),
            trace_pipe: OnceLock::new(),
            compile_ms: t0.elapsed().as_secs_f64() * 1e3,
            rq_eligible,
            rq_procedural: procedural,
            rq_disabled_reason,
            rq: OnceLock::new(),
            rq_failed: AtomicBool::new(false),
        })
    }

    /// Lazily compiles and returns the T2 ray-query pipelines when eligible.
    pub(super) fn ensure_rq_pipes(&self) -> Result<&RqPipes, String> {
        if !self.rq_eligible {
            return Err(self.rq_disabled_reason.clone().unwrap_or_else(|| "T2 is not available".to_string()));
        }
        let res = self.rq.get_or_init(|| RqPipes::new(&self.rd, self.rq_procedural));
        res.as_ref().map_err(|e| e.clone())
    }

    /// Why T2 is not available on this tracer (`None` if eligible and not failed).
    pub fn rq_error(&self) -> Option<String> {
        if let Some(reason) = &self.rq_disabled_reason {
            return Some(reason.clone());
        }
        match self.rq.get() {
            Some(Err(e)) => Some(e.clone()),
            _ => None,
        }
    }

    /// Whether a scene of `n_tri` triangles and `n_other` spheres/capsules qualifies for T2 under [`TierChoice::Auto`].
    fn scene_qualifies_for_t2(n_tri: usize, n_other: usize) -> bool {
        n_tri >= T2_MIN_TRIANGLES && n_tri >= 4 * n_other
    }

    /// The bindings 0 to 9, the volume bindings 11 to 13 and the texture layers and sampler 14, 15 shared by both tiers (10 is the
    /// TLAS of T2).
    pub(super) fn layout_entries(
        rd_only: wgpu::BufferBindingType,
        rw: wgpu::BufferBindingType,
    ) -> Vec<wgpu::BindGroupLayoutEntry> {
        let mut v = vec![
            entry(0, wgpu::BufferBindingType::Uniform, false, Some(FRAME_SIZE)),
            entry(1, wgpu::BufferBindingType::Uniform, true, Some(TILE_SIZE)),
            entry(2, rw, false, None),
            entry(3, rw, false, None),
            entry(4, rd_only, false, None),
            entry(5, rd_only, false, None),
            entry(6, rd_only, false, None),
            entry(7, rd_only, false, None),
            entry(8, rd_only, false, None),
            entry(9, rw, false, None),
        ];
        v.extend(super::volume::VolumeBinding::layout_entries(11));
        v.push(float_texture_entry(14, wgpu::ShaderStages::COMPUTE, true, wgpu::TextureViewDimension::D2Array));
        v.push(wgpu::BindGroupLayoutEntry {
            binding: 15,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        });
        v
    }

    /// Whether T2 pipelines are eligible (and have not failed compilation or runtime).
    pub fn rq_usable(&self) -> bool {
        self.rq_eligible && !self.rq_failed.load(Ordering::Relaxed) && !matches!(self.rq.get(), Some(Err(_)))
    }

    /// Whether the T2 tier of this tracer keeps the spheres and capsules as procedural box geometry (`None` without T2).
    pub fn rq_procedural(&self) -> Option<bool> {
        self.rq_usable().then_some(self.rq_procedural)
    }

    /// The tier a render of `sc` with `choice` would start with.
    pub fn tier_for(&self, sc: &PtScene, choice: TierChoice) -> Tier {
        match choice {
            TierChoice::T1 => Tier::T1,
            TierChoice::T2 => Tier::T2,
            TierChoice::Auto => {
                // T2 pays off on large triangle meshes only: at 1920 x 1080 on Apple M4 Max it was 2.6 times faster than T1 on 87k
                // triangles and 1.2 times on 16k, but 1.2 to 1.6 times slower on scenes of 1k triangles or mostly spheres / capsules
                let n_tri = sc.cpu.tris.len();
                let n_other = sc.cpu.spheres.len() + sc.cpu.capsules.len();
                if self.rq_usable() && sc.has_rq() && Self::scene_qualifies_for_t2(n_tri, n_other) {
                    Tier::T2
                } else {
                    Tier::T1
                }
            }
        }
    }

    pub fn adapter(&self) -> String {
        self.rd.caps.adapter.name.clone()
    }

    /// Builds the BVHs of `geom` and uploads the scene with its lights.
    pub fn prepare(&self, geom: &PtGeometry, lighting: &PtLighting, quality: BuildQuality) -> Result<PtScene, String> {
        let cpu = PtCpu::build(geom, quality);
        self.upload(cpu, geom, lighting)
    }

    /// As [`prepare`](Self::prepare), forcing T2 acceleration structure construction even for small scenes
    /// (used by tier-agreement verification in `pt_rq::check_g3`).
    pub(super) fn prepare_with_rq(
        &self,
        geom: &PtGeometry,
        lighting: &PtLighting,
        quality: BuildQuality,
    ) -> Result<PtScene, String> {
        let cpu = PtCpu::build(geom, quality);
        self.upload_inner(cpu, geom, lighting, true)
    }

    pub fn upload(&self, cpu: PtCpu, geom: &PtGeometry, lighting: &PtLighting) -> Result<PtScene, String> {
        self.upload_inner(cpu, geom, lighting, false)
    }

    fn upload_inner(
        &self,
        cpu: PtCpu,
        geom: &PtGeometry,
        lighting: &PtLighting,
        force_rq: bool,
    ) -> Result<PtScene, String> {
        let t0 = Instant::now();
        let limits = &self.rd.caps.limits;
        let max = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);
        let check = |what: &str, bytes: usize| {
            if bytes as u64 > max {
                Err(format!(
                    "{what} need {bytes} bytes, more than the storage binding limit of {max}; use --preset raster"
                ))
            } else {
                Ok(())
            }
        };
        check("BVH nodes", cpu.nodes.len() * 32)?;
        check("triangles", cpu.tris.len() * 48)?;
        check("triangle attributes", cpu.vattr.len() * 16)?;
        check("spheres and capsules", cpu.prims.len() * 16)?;

        let lut = cmap_lut(geom.cmap);
        let env = match &lighting.env {
            pt_scene::Environment::Hdri(m) => {
                let cdf: HdriCdf = m.build_cdf();
                Some((m.clone(), cdf))
            }
            _ => None,
        };
        let (_, tex_rec) = geom.tex_records();
        let (data, layout) =
            assemble_data(&geom.materials, &lut, comp_tables(), env.as_ref().map(|(m, c)| (m.as_ref(), c)), &tex_rec);
        check("environment and tables", data.len() * 4)?;
        let ro = wgpu::BufferUsages::STORAGE;
        let rd = &self.rd;
        // a binding of a runtime-sized array needs room for one element, also when a scene has no node or triangle
        let padded = |b: &[u8], min: usize| -> Vec<u8> {
            let mut v = b.to_vec();
            if v.len() < min {
                v.resize(min, 0);
            }
            v
        };
        // Defer T2 pipeline compilation and BLAS/TLAS build until a scene actually qualifies for T2 (or force_rq is set).
        let want_t2 = self.rq_usable()
            && (force_rq || Self::scene_qualifies_for_t2(cpu.tris.len(), cpu.spheres.len() + cpu.capsules.len()));
        let rq_pipes = if want_t2 { self.ensure_rq_pipes().ok() } else { None };
        // the triangle buffer is also the vertex buffer of the BLAS (T2): 16-byte records, three per triangle
        let tri_usage = if rq_pipes.is_some() { ro | wgpu::BufferUsages::BLAS_INPUT } else { ro };
        let tris = buffer_with(rd, "pt tris", tri_usage, &padded(bytemuck::cast_slice(&cpu.tris), 48));
        let (rq, rq_error) = match rq_pipes {
            Some(pipes) => match RqScene::build(rd, pipes, &cpu, &tris) {
                Ok(r) => (Some(r), None),
                Err(e) => (None, Some(e)),
            },
            None if !want_t2 && self.rq_usable() => (None, None),
            None if self.rq_failed.load(Ordering::Relaxed) => {
                (None, Some("a T2 render failed earlier on this device".to_string()))
            }
            None => (None, self.rq_error()),
        };
        let lo_z = cpu
            .roots
            .iter()
            .filter(|r| **r != NONE)
            .map(|r| cpu.nodes[*r as usize].bmin[2])
            .fold(f32::INFINITY, f32::min);
        let ground_z = if lo_z.is_finite() { lo_z - 1.0e-3 } else { -1.0 };
        let scene = PtScene {
            light: lighting.derived(),
            lighting: lighting.clone(),
            layout,
            env_dims: env.as_ref().map_or([0, 0], |(m, _)| [m.w as u32, m.h as u32]),
            nodes: buffer_with(rd, "pt nodes", ro, &padded(bytemuck::cast_slice(&cpu.nodes), 32)),
            tris,
            vattr: buffer_with(rd, "pt vattr", ro, &padded(bytemuck::cast_slice(&cpu.vattr), 64)),
            prims: buffer_with(rd, "pt prims", ro, bytemuck::cast_slice(&cpu.prims)),
            data: buffer_with(rd, "pt data", ro, bytemuck::cast_slice(&data)),
            vol: super::volume::VolumeBinding::new(rd, geom.volume.as_ref(), &cpu.space),
            tex: TexArray::new(rd, &geom.textures),
            cpu,
            upload_ms: 0.0,
            rq,
            rq_error,
            rq_dirty: false,
            ground_z,
            sig: SceneSig::of(geom, lighting),
        };
        rd.wait_timeout(Duration::from_secs(15))?;
        Ok(PtScene { upload_ms: t0.elapsed().as_secs_f64() * 1e3, ..scene })
    }

    /// Attempts an in-place BVH refit of `sc` without blocking or rebuilding the scene.
    pub fn try_refit(&self, sc: &mut PtScene, geom: &PtGeometry, lighting: &PtLighting) -> RefitAttempt {
        let sig = SceneSig::of(geom, lighting);
        if !sc.sig.same_as(&sig) {
            return RefitAttempt::Incompatible;
        }
        let same_counts = geom.tris.len() == sc.cpu.tris.len()
            && geom.spheres.len() == sc.cpu.spheres.len()
            && geom.capsules.len() == sc.cpu.capsules.len();
        if !same_counts {
            return RefitAttempt::Incompatible;
        }
        let Some(st) = sc.cpu.refit(geom) else {
            return RefitAttempt::Incompatible;
        };
        let rd = &self.rd;
        let cpu = &sc.cpu;
        rd.queue.write_buffer(&sc.nodes, 0, bytemuck::cast_slice(&cpu.nodes));
        rd.queue.write_buffer(&sc.tris, 0, bytemuck::cast_slice(&cpu.tris));
        rd.queue.write_buffer(&sc.vattr, 0, bytemuck::cast_slice(&cpu.vattr));
        rd.queue.write_buffer(&sc.prims, 0, bytemuck::cast_slice(&cpu.prims));
        if sc.layout.tex_rec != NONE {
            // the object-frame corners of the textured triangles (same count, checked by the signature)
            let (_, rec) = geom.tex_records();
            rd.queue.write_buffer(&sc.data, sc.layout.tex_rec as u64 * 4, bytemuck::cast_slice(&rec));
        }
        sc.light = lighting.derived();
        sc.lighting = lighting.clone();
        if sc.rq.is_some() {
            sc.rq_dirty = true;
        }
        if st.degraded() {
            return RefitAttempt::Degraded;
        }
        RefitAttempt::Refit(st)
    }

    /// Brings `sc` to the state of `geom` and `lighting`. When the new frame has the primitives, materials, colormap and environment
    /// map of the scene (an animation frame or a result frame of one model, no volume) the trees are refitted, the buffers
    /// rewritten and, with T2, the acceleration structures marked for a rebuild ([`PtScene::record_updates`] puts it in a command
    /// encoder, or [`update_scene_blocking`](Self::update_scene_blocking)); the render space stays. Otherwise, and when the refitted
    /// trees cost more than 1.5 times the built ones to traverse, a new scene is built and uploaded in its place.
    pub fn update_scene(
        &self,
        sc: &mut PtScene,
        geom: &PtGeometry,
        lighting: &PtLighting,
        quality: BuildQuality,
    ) -> Result<SceneUpdate, String> {
        let degraded_refit = match self.try_refit(sc, geom, lighting) {
            RefitAttempt::Refit(st) => return Ok(SceneUpdate::Refit(st)),
            RefitAttempt::Degraded => true,
            RefitAttempt::Incompatible => false,
        };
        let cpu = PtCpu::build(geom, quality);
        *sc = self.upload(cpu, geom, lighting)?;
        Ok(SceneUpdate::Rebuilt { degraded_refit })
    }

    /// Replaces the lights of an uploaded scene without an upload when the environment keeps its map (the same `Arc`) or stays
    /// uniform: the sun, a uniform sky, the map's intensity and rotation and the ground are constants of the frame. False (and
    /// nothing changed) when the map differs: then use [`update_scene`](Self::update_scene).
    pub fn set_lighting(&self, sc: &mut PtScene, lighting: &PtLighting) -> bool {
        let same = match (&sc.lighting.env, &lighting.env) {
            (pt_scene::Environment::Hdri(a), pt_scene::Environment::Hdri(b)) => Arc::ptr_eq(a, b),
            (pt_scene::Environment::Uniform(_), pt_scene::Environment::Uniform(_)) => true,
            _ => false,
        };
        if same {
            sc.light = lighting.derived();
            sc.lighting = lighting.clone();
        }
        same
    }

    /// As [`update_scene`](Self::update_scene), then records the T2 rebuild, submits it and waits (headless use and the timing checks).
    pub fn update_scene_blocking(
        &self,
        sc: &mut PtScene,
        geom: &PtGeometry,
        lighting: &PtLighting,
        quality: BuildQuality,
    ) -> Result<SceneUpdate, String> {
        let u = self.update_scene(sc, geom, lighting, quality)?;
        let mut enc =
            self.rd.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("pt scene update") });
        sc.record_updates(&self.rd, &mut enc);
        self.rd.queue.submit([enc.finish()]);
        self.rd.wait_timeout(Duration::from_secs(15))?;
        Ok(u)
    }

    /// Records the samples of one live frame into `enc` without submitting, waiting or reading anything back.
    ///
    /// The accumulation buffer `t.accum` is cleared and receives the sum of `f.spp` samples (`rgb`, and in `a` the number of samples
    /// whose camera ray hit a surface); sample indices run from `f.sample0`, so the noise differs between frames. The first sample
    /// of the frame also writes the G-buffer of its primary hit to `t.gbuf[f.gbuf_index]`: four `vec4<f32>` per pixel, (position in
    /// render space, field value), (shading normal, id; -1 without a hit), (albedo, scalar flag) and (foreground radiance, background weight).
    /// `f.opts.live` is set by this call. One compute pass per sample, tiles of `opts.tile` pixels.
    pub fn encode_live(
        &self,
        enc: &mut wgpu::CommandEncoder,
        t: &mut PtLiveTargets,
        f: &PtLiveFrame,
        ts: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) -> Result<(), String> {
        let rd = &self.rd;
        if f.camera.width != t.w || f.camera.height != t.h {
            return Err(format!(
                "live render: the camera is {} x {} but the targets are {} x {}",
                f.camera.width, f.camera.height, t.w, t.h
            ));
        }
        let pt_pipe = self.pt_pipe_for(f.tier, f.opts.spectral)?;
        let opts = PtOptions { live: true, ..f.opts.clone() };
        let frame = self.frame(f.scene, f.camera, &opts);
        rd.queue.write_buffer(&t.frame, 0, bytemuck::bytes_of(&frame));
        let spp = f.spp.max(1);
        let tile = (opts.tile.clamp(64, 1024) / 8) * 8;
        let (tx, ty) = (t.w.div_ceil(tile), t.h.div_ceil(tile));
        let n = tx * ty;
        let slots = n * spp;
        if slots > t.tile_slots {
            t.tile_slots = slots.next_power_of_two();
            t.tiles = buffer_empty(
                rd,
                "pt live tiles",
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                t.tile_slots as u64 * SLOT,
            );
        }
        let mut bytes = vec![0u8; slots as usize * SLOT as usize];
        for smp in 0..spp {
            for j in 0..ty {
                for i in 0..tx {
                    let (x0, y0) = (i * tile, j * tile);
                    let rec = TileGpu {
                        rect: [x0, y0, tile.min(t.w - x0), tile.min(t.h - y0)],
                        smp: [f.sample0.wrapping_add(smp), (smp == 0) as u32, 0, 0],
                    };
                    let off = ((smp * n + j * tx + i) as usize) * SLOT as usize;
                    bytes[off..off + TILE_SIZE as usize].copy_from_slice(bytemuck::bytes_of(&rec));
                }
            }
        }
        rd.queue.write_buffer(&t.tiles, 0, &bytes);
        let gbuf = t.gbuf.get(f.gbuf_index).ok_or("live render: G-buffer index out of range")?;
        let bind = self.bind(f.tier, &t.frame, &t.tiles, &t.accum, &t.counters, f.scene, gbuf)?;
        enc.clear_buffer(&t.accum, 0, None);
        let mut ts = ts;
        for smp in 0..spp {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pt live"),
                timestamp_writes: if smp == 0 { ts.take() } else { None },
            });
            pass.set_pipeline(pt_pipe);
            for slot in 0..n {
                pass.set_bind_group(0, &bind, &[(smp * n + slot) * SLOT as u32]);
                pass.dispatch_workgroups(tile.div_ceil(8), tile.div_ceil(8), 1);
            }
        }
        Ok(())
    }

    fn frame(&self, sc: &PtScene, cam: &PtCamera, o: &PtOptions) -> FrameGpu {
        let l = &sc.light;
        let mut flags = 0;
        if matches!(o.mode, ColorMode::DataFaithful | ColorMode::DataFlat) {
            flags |= FLAG_DATA_FAITHFUL;
        }
        if o.mode == ColorMode::DataFlat {
            flags |= FLAG_FLAT;
        }
        if o.spectral {
            flags |= FLAG_SPECTRAL;
        }
        if !o.jitter {
            flags |= FLAG_NO_JITTER;
        }
        if !o.compensation {
            flags |= FLAG_NO_COMP;
        }
        if sc.cpu.has_transparent {
            flags |= FLAG_TRANSPARENT;
        }
        if sc.cpu.has_transmissive {
            flags |= FLAG_TRANSMISSIVE;
        }
        if o.live {
            flags |= FLAG_LIVE;
        }
        if !o.shadows {
            flags |= FLAG_NO_SHADOW;
        }
        if !o.ao {
            flags |= FLAG_NO_AO;
        }
        let (sun_dir, sun_rad) = match &sc.lighting.sun {
            Some(s) if l.p_sun > 0.0 => {
                let n = (s.dir[0] * s.dir[0] + s.dir[1] * s.dir[1] + s.dir[2] * s.dir[2]).sqrt().max(1e-300);
                (
                    [(s.dir[0] / n) as f32, (s.dir[1] / n) as f32, (s.dir[2] / n) as f32, l.sun_h as f32],
                    [l.sun_radiance[0], l.sun_radiance[1], l.sun_radiance[2], 1.0],
                )
            }
            _ => ([0.0, 0.0, 1.0, 0.0], [0.0; 4]),
        };
        let env = match &sc.lighting.env {
            pt_scene::Environment::Uniform(c) => [c[0], c[1], c[2], 0.0],
            pt_scene::Environment::Hdri(_) => [0.0, 0.0, 0.0, 1.0],
        };
        // Bypass E_ref normalization completely in PhysicalSensor mode so absolute radiometric W/(m^2*sr) values drive pixel brightness.
        let k_exp = if o.mode == ColorMode::PhysicalSensor { 1.0 } else { l.k_exp };
        // Ground height latched on full scene build/reset so vibrating bodies do not bounce the floor plane.
        let stage = sc.lighting.stage;
        let ground_mode = match stage.ground {
            super::env::GroundMode::None => 0.0,
            super::env::GroundMode::Plane => 1.0,
            super::env::GroundMode::ShadowCatcher => 2.0,
        };
        let ground_z = sc.ground_z;
        let (cp, lay) = (&sc.cpu, &sc.layout);
        FrameGpu {
            cam_o: [cam.o[0], cam.o[1], cam.o[2], 0.0],
            cam_f: [cam.f[0], cam.f[1], cam.f[2], 0.0],
            cam_r: [cam.r[0], cam.r[1], cam.r[2], 0.0],
            cam_u: [cam.u[0], cam.u[1], cam.u[2], 0.0],
            cam_c: [cam.c[0], cam.c[1], cam.scale, if cam.ortho { 1.0 } else { 0.0 }],
            sun_dir,
            sun_rad,
            env,
            light: [l.p_sun, l.p_env, k_exp, S_MAX],
            img: [cam.width, cam.height, 0, 0],
            cfg: [o.max_depth.max(1), flags, o.seed, RR_DEPTH],
            roots: [cp.roots[0], cp.roots[1], cp.roots[2], cp.sphere_base],
            roots2: [cp.capsule_base, cp.spheres.len() as u32, cp.prim_words, 0],
            offs0: [lay.mat, lay.cmap, lay.e1, lay.ed],
            offs1: [lay.ebar, lay.env_marg, lay.env_cond, lay.env_tex],
            env_dims: [sc.env_dims[0], sc.env_dims[1], 0, 0],
            stage: [ground_mode, ground_z, pt_scene::GROUND_ALBEDO, l.e_ground as f32],
            stage2: [
                sc.cpu.space.radius as f32,
                if stage.env_visible { 1.0 } else { 0.0 },
                stage.env_scale.max(0.0),
                stage.env_rot,
            ],
            texp: [lay.tex_rec, sc.tex.layers, 0, 0],
        }
    }

    fn bind(
        &self,
        tier: Tier,
        frame: &wgpu::Buffer,
        tile: &wgpu::Buffer,
        accum: &wgpu::Buffer,
        counters: &wgpu::Buffer,
        sc: &PtScene,
        rayio: &wgpu::Buffer,
    ) -> Result<wgpu::BindGroup, String> {
        let mut entries = vec![
            wgpu::BindGroupEntry { binding: 0, resource: frame.as_entire_binding() },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: tile,
                    offset: 0,
                    size: std::num::NonZeroU64::new(TILE_SIZE),
                }),
            },
            wgpu::BindGroupEntry { binding: 2, resource: accum.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: counters.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: sc.nodes.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: sc.tris.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: sc.vattr.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 7, resource: sc.prims.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 8, resource: sc.data.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 9, resource: rayio.as_entire_binding() },
        ];
        entries.extend(sc.vol.entries(11));
        entries.push(wgpu::BindGroupEntry { binding: 14, resource: wgpu::BindingResource::TextureView(&sc.tex.view) });
        entries.push(wgpu::BindGroupEntry { binding: 15, resource: wgpu::BindingResource::Sampler(&sc.tex.sampler) });
        let layout = match tier {
            Tier::T1 => &self.bgl,
            Tier::T2 => {
                let pipes = self.ensure_rq_pipes()?;
                let Some(rqs) = &sc.rq else {
                    return Err("T2 needs the acceleration structures of the scene".to_string());
                };
                entries.push(wgpu::BindGroupEntry { binding: 10, resource: rqs.tlas.as_binding() });
                &pipes.bgl
            }
        };
        Ok(self.rd.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pt bind"),
            layout,
            entries: &entries,
        }))
    }

    /// Lazily compiles and returns the T1 spectral (`SPEC_ON = true`) `pt_main` pipeline.
    fn t1_spec_pipe(&self) -> Result<&wgpu::ComputePipeline, String> {
        let res = self.pt_pipe_spec.get_or_init(|| {
            let source = shader_source(None, true);
            with_error_scopes(&self.rd, || {
                let module = self.rd.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("pt spec"),
                    source: wgpu::ShaderSource::Wgsl(Cow::Owned(source)),
                });
                self.rd.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("pt_main spec"),
                    layout: Some(&self.layout),
                    module: &module,
                    entry_point: Some("pt_main"),
                    compilation_options: Default::default(),
                    cache: None,
                })
            })
            .map_err(|e| format!("pt_*.wgsl spectral: {e}"))
        });
        res.as_ref().map_err(|e| e.clone())
    }

    /// The integrator (`pt_main`) compute pipeline of `tier`, specialized for RGB (`false`) or spectral (`true`).
    fn pt_pipe_for(&self, tier: Tier, spectral: bool) -> Result<&wgpu::ComputePipeline, String> {
        match tier {
            Tier::T1 => {
                if spectral {
                    self.t1_spec_pipe()
                } else {
                    Ok(&self.pt_pipe_rgb)
                }
            }
            Tier::T2 => {
                let pipes = self.ensure_rq_pipes().map_err(|e| format!("T2 is not available: {e}"))?;
                if spectral {
                    pipes.pt_pipe_spec(&self.rd).map_err(|e| format!("T2 spectral is not available: {e}"))
                } else {
                    Ok(&pipes.pt_pipe_rgb)
                }
            }
        }
    }

    /// The diagnostic ray-query (`trace_main`) compute pipeline of `tier`, compiled lazily on first call.
    fn trace_pipe(&self, tier: Tier) -> Result<&wgpu::ComputePipeline, String> {
        match tier {
            Tier::T1 => {
                let res = self.trace_pipe.get_or_init(|| {
                    with_error_scopes(&self.rd, || {
                        self.rd.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                            label: Some("trace_main"),
                            layout: Some(&self.layout),
                            module: &self.module,
                            entry_point: Some("trace_main"),
                            compilation_options: Default::default(),
                            cache: None,
                        })
                    })
                    .map_err(|e| format!("pt_*.wgsl trace_main: {e}"))
                });
                res.as_ref().map_err(|e| e.clone())
            }
            Tier::T2 => self.ensure_rq_pipes()?.trace_pipe(&self.rd),
        }
    }

    /// Renders `opts.spp` samples per pixel (fewer when the time budget ends first). With [`TierChoice::Auto`] the render uses T2
    /// when the device and the scene have it; a device or validation error during a T2 render discards its image, switches this
    /// tracer to T1 for the rest of the process and repeats the render with T1 (the reason is `stats.tier_note`).
    pub fn render(&self, sc: &PtScene, cam: &PtCamera, opts: &PtOptions) -> Result<PtRender, String> {
        let start = self.tier_for(sc, opts.tier);
        let mut note = None;
        if start == Tier::T2 {
            let _ = self.rd.take_errors(); // errors of earlier work are not T2's
            let attempt = with_error_scopes(&self.rd, || self.render_tier(Tier::T2, sc, cam, opts));
            let failure = match attempt {
                Ok(Ok(r)) if r.stats.device_errors.is_empty() => return Ok(r),
                Ok(Ok(r)) => r.stats.device_errors.join("; "),
                Ok(Err(e)) | Err(e) => e,
            };
            if opts.tier == TierChoice::T2 {
                return Err(format!("T2 render failed: {failure}"));
            }
            self.rq_failed.store(true, Ordering::Relaxed);
            note = Some(format!("T2 abandoned after a device error: {failure}"));
        } else if opts.tier == TierChoice::Auto && !self.rq_usable() {
            note = self.rq_error().or_else(|| {
                self.rq_failed.load(Ordering::Relaxed).then(|| "a T2 render failed earlier on this device".to_string())
            });
        } else if opts.tier == TierChoice::Auto {
            note = sc.rq_error.clone();
        }
        let mut r = self.render_tier(Tier::T1, sc, cam, opts)?;
        r.stats.tier_note = note;
        Ok(r)
    }

    /// One render with the pipelines of `tier` (no fallback).
    pub fn render_tier(&self, tier: Tier, sc: &PtScene, cam: &PtCamera, opts: &PtOptions) -> Result<PtRender, String> {
        let rd = &self.rd;
        let pt_pipe = self.pt_pipe_for(tier, opts.spectral)?;
        if let Some(why) = rd.lost() {
            return Err(format!("the graphics device was lost ({why}); use --preset raster"));
        }
        let t_all = Instant::now();
        let (w, h) = (cam.width.max(1), cam.height.max(1));
        let frame = self.frame(sc, cam, opts);
        let accum_bytes = w as u64 * h as u64 * 16;
        let max_binding = rd.caps.limits.max_storage_buffer_binding_size.min(rd.caps.limits.max_buffer_size);
        if accum_bytes > max_binding {
            return Err(format!(
                "the image accumulation buffer ({w} x {h} x 16 B = {accum_bytes} B) is larger than the storage binding limit of {max_binding} B; use a smaller --size or --preset raster"
            ));
        }
        let frame_buf = buffer_with(rd, "pt frame", wgpu::BufferUsages::UNIFORM, bytemuck::bytes_of(&frame));
        let storage_rw = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        let accum = buffer_empty(rd, "pt accum", storage_rw, accum_bytes);
        let counters = buffer_empty(rd, "pt counters", storage_rw, 16);
        let rayio = buffer_empty(rd, "pt rayio", storage_rw, 16);
        const SAMPLE_BATCH: u32 = 8;
        let max_tiles = (w.div_ceil(64) * h.div_ceil(64)) as u64;
        // Keep per-batch rays comfortably below u32::MAX on the device ray counter and stay within uniform buffer limits.
        let max_bounces_est = if opts.max_depth < 16 { opts.max_depth as u64 + 6 } else { opts.max_depth as u64 };
        let rays_per_sample =
            (w as u64).saturating_mul(h as u64).saturating_mul(max_bounces_est.max(1) * 4 + 8).max(1);
        let max_safe_batch = (2_000_000_000u64 / rays_per_sample).clamp(1, SAMPLE_BATCH as u64) as u32;
        let max_buf_batch =
            (rd.caps.limits.max_buffer_size / (max_tiles * SLOT).max(1)).clamp(1, SAMPLE_BATCH as u64) as u32;
        let max_batch = max_safe_batch.min(max_buf_batch).max(1);
        let tile_buf = buffer_empty(
            rd,
            "pt tiles",
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            max_tiles * max_batch as u64 * SLOT,
        );
        let bind = self.bind(tier, &frame_buf, &tile_buf, &accum, &counters, sc, &rayio)?;

        let tiles_of = |tile: u32| (w.div_ceil(tile), h.div_ceil(tile));
        let write_slots_batch = |tile: u32, sample0: u32, count: u32| -> u32 {
            let (tx, ty) = tiles_of(tile);
            let n = tx * ty;
            let mut bytes = vec![0u8; (n * count) as usize * SLOT as usize];
            for s in 0..count {
                let sample = sample0 + s;
                for j in 0..ty {
                    for i in 0..tx {
                        let (x0, y0) = (i * tile, j * tile);
                        let t = TileGpu { rect: [x0, y0, tile.min(w - x0), tile.min(h - y0)], smp: [sample, 0, 0, 0] };
                        let off = ((s * n + j * tx + i) as usize) * SLOT as usize;
                        bytes[off..off + TILE_SIZE as usize].copy_from_slice(bytemuck::bytes_of(&t));
                    }
                }
            }
            rd.queue.write_buffer(&tile_buf, 0, &bytes);
            n
        };
        let encode_tile = |enc: &mut wgpu::CommandEncoder, slot: u32, tile: u32| {
            let mut pass =
                enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("pt tile"), timestamp_writes: None });
            pass.set_pipeline(pt_pipe);
            pass.set_bind_group(0, &bind, &[slot * SLOT as u32]);
            pass.dispatch_workgroups(tile.div_ceil(8), tile.div_ceil(8), 1);
        };
        let reset = || {
            let mut enc = rd.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("pt reset") });
            enc.clear_buffer(&accum, 0, None);
            enc.clear_buffer(&counters, 0, None);
            rd.queue.submit([enc.finish()]);
            rd.wait();
        };
        // The ray counter is a u32 on the device and wraps within a large render: it is read and cleared after each batch and summed here.
        let mut rays_total = 0u64;
        let drain_rays = |total: &mut u64| -> Result<(), String> {
            let c: Vec<u32> = bytemuck::pod_collect_to_vec(&read_buffer(rd, &counters, 16)?);
            *total += c[0] as u64;
            let mut enc = rd.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("pt drain") });
            enc.clear_buffer(&counters, 0, Some(4));
            rd.queue.submit([enc.finish()]);
            rd.wait();
            Ok(())
        };
        let shrink = |tile: u32, ms: f64, target: f64| -> u32 {
            let k = (0.7 * target / ms.max(1e-3)).sqrt().min(1.0);
            (((tile as f64 * k) as u32) / 8 * 8).clamp(64, tile)
        };

        let is_cancelled = || opts.cancel.as_ref().is_some_and(|c| c.load(Ordering::Relaxed));

        // ---- probe: sample 0 encoded into one submission and one wait; shrink only if mean per-tile time exceeds 2x target
        let spp = opts.spp.max(1);
        let target = opts.target_dispatch_ms.max(1.0);
        let mut tile = (opts.tile.clamp(64, 1024) / 8) * 8;
        let mut gpu_ms = 0.0;
        let mut dispatches = 0u64;
        let mut tile_changes = 0u32;
        let (mut max_ms, mut mean_ms);
        loop {
            if is_cancelled() {
                return Err(CANCELLED.to_string());
            }
            let n = write_slots_batch(tile, 0, 1);
            let mut enc =
                rd.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("pt probe") });
            for slot in 0..n {
                encode_tile(&mut enc, slot, tile);
            }
            let t = Instant::now();
            rd.queue.submit([enc.finish()]);
            rd.wait();
            let pass0_ms = t.elapsed().as_secs_f64() * 1e3;
            gpu_ms += pass0_ms;
            dispatches += n as u64;
            mean_ms = pass0_ms / n.max(1) as f64;
            max_ms = mean_ms;
            if mean_ms > target * 2.0 && tile > 64 {
                tile = shrink(tile, mean_ms, target);
                tile_changes += 1;
                reset();
                continue;
            }
            break;
        }
        drain_rays(&mut rays_total)?;
        let mut ntiles = tiles_of(tile).0 * tiles_of(tile).1;
        let mut pass_ms = Vec::with_capacity(spp as usize);
        pass_ms.push(mean_ms * ntiles as f64);
        let mut done = 1u32;

        // ---- remaining samples: batched across up to `max_batch` samples per wait and counter drain
        while done < spp {
            if is_cancelled() {
                return Err(CANCELLED.to_string());
            }
            if let Some(b) = opts.time_budget_ms
                && t_all.elapsed().as_secs_f64() * 1e3 > b
            {
                break;
            }
            let mut batch = (spp - done).min(max_batch);
            if let Some(b) = opts.time_budget_ms {
                let remain_ms = (b - t_all.elapsed().as_secs_f64() * 1e3).max(0.0);
                let est_spp = pass_ms.last().copied().unwrap_or(mean_ms * ntiles.max(1) as f64).max(0.1);
                let fit = (remain_ms / est_spp).floor() as u32;
                batch = batch.min(fit.max(1));
            }
            ntiles = write_slots_batch(tile, done, batch);
            let total_tiles = ntiles * batch;
            let est_tile = pass_ms.last().copied().unwrap_or(mean_ms * ntiles.max(1) as f64) / ntiles.max(1) as f64;
            let group = ((target / est_tile.max(0.02)).floor() as u32).clamp(1, total_tiles.max(1));
            let t = Instant::now();
            let mut slot = 0u32;
            while slot < total_tiles {
                if is_cancelled() {
                    rd.wait();
                    return Err(CANCELLED.to_string());
                }
                let mut enc =
                    rd.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("pt pass") });
                for s in slot..(slot + group).min(total_tiles) {
                    encode_tile(&mut enc, s, tile);
                }
                rd.queue.submit([enc.finish()]);
                slot += group;
            }
            rd.wait();
            if is_cancelled() {
                return Err(CANCELLED.to_string());
            }
            let batch_ms = t.elapsed().as_secs_f64() * 1e3;
            let per_spp_ms = batch_ms / batch as f64;
            gpu_ms += batch_ms;
            dispatches += total_tiles as u64;
            for _ in 0..batch {
                pass_ms.push(per_spp_ms);
            }
            drain_rays(&mut rays_total)?;
            done += batch;
            // the tile follows the measured time (the image does not depend on it)
            if per_spp_ms / ntiles.max(1) as f64 > target * 2.0 && tile > 64 {
                tile = shrink(tile, per_spp_ms / ntiles.max(1) as f64, target);
                tile_changes += 1;
            }
        }

        let c: Vec<u32> = bytemuck::pod_collect_to_vec(&read_buffer(rd, &counters, 16)?);
        let acc: Vec<f32> = bytemuck::pod_collect_to_vec(&read_buffer(rd, &accum, accum_bytes)?);
        let device_errors = rd.take_errors();
        if !device_errors.is_empty() {
            return Err(format!("device errors during the render: {}; use --preset raster", device_errors.join("; ")));
        }
        let mut sorted = pass_ms.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let rays = rays_total;
        let stats = PtStats {
            rays,
            samples: w as u64 * h as u64 * done as u64, // every pass covers every pixel; the device counter would wrap at 2^32
            // (the shader's counter c[1] is no longer read)
            bad_samples: c[2],
            clipped_samples: c[3],
            spp: done,
            gpu_ms,
            ms_per_spp_median: sorted.get(sorted.len() / 2).copied().unwrap_or(0.0),
            mrays_per_s: rays as f64 / (gpu_ms * 1e3).max(1e-9),
            tile,
            tile_changes,
            max_dispatch_ms: max_ms,
            dispatches,
            tiles_per_pass: ntiles,
            device_errors,
            tier: tier.label(),
            tier_note: None,
        };
        Ok(PtRender { width: w, height: h, accum: acc, spp: done, stats })
    }

    /// Closest hit of `rays` (origin, unit direction; render space) through the BVH traversal of the shader (tier T1).
    pub fn trace_rays(&self, sc: &PtScene, rays: &[([f32; 3], [f32; 3])]) -> Result<Vec<RayHit>, String> {
        self.trace_rays_tier(Tier::T1, sc, rays)
    }

    /// As [`trace_rays`](Self::trace_rays) with the traversal of `tier`.
    pub fn trace_rays_tier(
        &self,
        tier: Tier,
        sc: &PtScene,
        rays: &[([f32; 3], [f32; 3])],
    ) -> Result<Vec<RayHit>, String> {
        let res = self.trace_io(tier, sc, rays, None)?;
        let n = rays.len();
        Ok((0..n)
            .map(|i| {
                let (a, b) = (res[2 * i], res[2 * i + 1]);
                if a[1] < 0.0 {
                    RayHit { t: f32::MAX, kind: NONE, slot: 0, b: [0.0; 3] }
                } else {
                    RayHit { t: a[0], kind: a[1] as u32, slot: a[2] as u32, b: [b[0], b[1], b[2]] }
                }
            })
            .collect())
    }

    /// Whether anything blocks ray i on (0, `t_max[i]`), by the shadow-ray traversal of the shader (`occluded`, tier T1).
    pub fn occluded_rays(
        &self,
        sc: &PtScene,
        rays: &[([f32; 3], [f32; 3])],
        t_max: &[f32],
    ) -> Result<Vec<bool>, String> {
        if t_max.len() != rays.len() {
            return Err(format!("occluded_rays: {} rays but {} distances", rays.len(), t_max.len()));
        }
        let res = self.trace_io(Tier::T1, sc, rays, Some(t_max))?;
        Ok((0..rays.len()).map(|i| res[2 * i + 1][3] > 0.5).collect())
    }

    /// Runs `trace_main` on `rays` (with the shadow-ray test up to `t_occ[i]` when given); the 2 n result `vec4`s.
    fn trace_io(
        &self,
        tier: Tier,
        sc: &PtScene,
        rays: &[([f32; 3], [f32; 3])],
        t_occ: Option<&[f32]>,
    ) -> Result<Vec<[f32; 4]>, String> {
        let rd = &self.rd;
        let trace_pipe = self.trace_pipe(tier)?;
        let n = rays.len() as u32;
        if n == 0 {
            return Ok(vec![]);
        }
        let cam = PtCamera {
            o: [0.0; 3],
            f: [0.0, 0.0, 1.0],
            r: [1.0, 0.0, 0.0],
            u: [0.0, 1.0, 0.0],
            c: [0.0; 2],
            scale: 1.0,
            ortho: false,
            width: 1,
            height: 1,
        };
        let frame = self.frame(sc, &cam, &PtOptions::default());
        let frame_buf = buffer_with(rd, "pt frame", wgpu::BufferUsages::UNIFORM, bytemuck::bytes_of(&frame));
        let storage_rw = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        let accum = buffer_empty(rd, "pt accum", storage_rw, 16);
        let counters = buffer_empty(rd, "pt counters", storage_rw, 16);
        // layout of the buffer: n origins and directions interleaved (2 n vec4), then 2 n result vec4
        let mut io = vec![[0.0f32; 4]; 4 * n as usize];
        for (i, (o, d)) in rays.iter().enumerate() {
            io[2 * i] = [o[0], o[1], o[2], t_occ.map_or(0.0, |t| t[i].max(0.0))];
            io[2 * i + 1] = [d[0], d[1], d[2], 0.0];
        }
        let rayio = buffer_with(rd, "pt rayio", storage_rw, bytemuck::cast_slice(&io));
        let chunk = 1u32 << 16;
        let chunks = n.div_ceil(chunk);
        let tile_buf = buffer_empty(
            rd,
            "pt tiles",
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            chunks as u64 * SLOT,
        );
        let mut slots = vec![0u8; chunks as usize * SLOT as usize];
        for c in 0..chunks {
            let t = TileGpu { rect: [0; 4], smp: [0, c * chunk, chunk.min(n - c * chunk), n] };
            let off = c as usize * SLOT as usize;
            slots[off..off + TILE_SIZE as usize].copy_from_slice(bytemuck::bytes_of(&t));
        }
        rd.queue.write_buffer(&tile_buf, 0, &slots);
        let bind = self.bind(tier, &frame_buf, &tile_buf, &accum, &counters, sc, &rayio)?;
        let mut enc = rd.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("pt trace") });
        for c in 0..chunks {
            let mut pass = enc
                .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("pt trace"), timestamp_writes: None });
            pass.set_pipeline(trace_pipe);
            pass.set_bind_group(0, &bind, &[c * SLOT as u32]);
            pass.dispatch_workgroups(chunk.min(n - c * chunk).div_ceil(64), 1, 1);
        }
        rd.queue.submit([enc.finish()]);
        rd.wait_timeout(Duration::from_secs(15))?;
        let errors = rd.take_errors();
        if !errors.is_empty() {
            return Err(format!("trace dispatch failed: {}", errors.join("; ")));
        }
        let raw = read_buffer(rd, &rayio, 4 * n as u64 * 16)?;
        let out: Vec<[f32; 4]> = bytemuck::pod_collect_to_vec(&raw);
        Ok(out[2 * n as usize..].to_vec())
    }
}

// ------------------------------------------------------------------------------------------------ image

/// Shared ISO 12232:2019 physical-sensor pixel transform (cos^4 vignetting + optional shot/read noise + sRGB OETF).
fn phys_pixel_srgb(
    l: [f32; 3],
    px_idx: usize,
    w: u32,
    h: u32,
    phys_gain: f32,
    phys_cam: &PhysicalCameraSettings,
) -> [f32; 3] {
    let g = if w > 1 && h > 1 {
        let cx = 0.5 * w as f32;
        let cy = 0.5 * h as f32;
        let focal_est = phys_cam.focal_px(w as f32);
        let x = (px_idx as u32 % w) as f32 + 0.5 - cx;
        let y = (px_idx as u32 / w) as f32 + 0.5 - cy;
        let dx = x / focal_est;
        let dy = y / focal_est;
        let cos2 = 1.0 / (1.0 + dx * dx + dy * dy);
        let vig = 1.0 + (cos2 * cos2 - 1.0) * phys_cam.vignetting.clamp(0.0, 1.0);
        phys_gain * vig
    } else {
        phys_gain
    };
    let mut dl = [l[0].max(0.0) * g, l[1].max(0.0) * g, l[2].max(0.0) * g];
    if phys_cam.sensor_noise {
        let hsh = |k: u32| -> f32 {
            let mut v = (px_idx as u32)
                .wrapping_mul(374_761_393)
                .wrapping_add(k.wrapping_mul(668_265_263))
                .wrapping_add(1_442_695_041);
            v = (v ^ (v >> 13)).wrapping_mul(1_274_126_177);
            v ^= v >> 16;
            (v & 0xffff) as f32 / 32768.0 - 1.0
        };
        for ch in 0..3 {
            let sigma = (dl[ch] * 1.0e-3).sqrt() + 0.002;
            dl[ch] = (dl[ch] + hsh(ch as u32) * sigma).max(0.0);
        }
    }
    dl.map(|v| linear_to_srgb(v.clamp(0.0, 1.0)))
}

impl PtRender {
    /// Mean linear RGB over the samples that hit geometry, of pixel `(x, y)`; `None` when none did.
    pub fn pixel_rgb(&self, x: u32, y: u32) -> Option<[f32; 3]> {
        let k = 4 * (y * self.width + x) as usize;
        let a = self.accum[k + 3];
        (a > 0.0).then(|| [self.accum[k] / a, self.accum[k + 1] / a, self.accum[k + 2] / a])
    }

    /// The 8-bit RGBA image: the mean radiance of the samples that hit geometry through the tone curve of `mode` and the sRGB
    /// encoding, composited over the background `bg` (sRGB) with the fraction of samples that hit (anti-aliased edges).
    pub fn to_rgba8(&self, bg: [u8; 3], mode: ColorMode, exposure_ev: f32) -> Vec<u8> {
        self.to_rgba8_phys(bg, mode, exposure_ev, &PhysicalCameraSettings::default())
    }

    /// As [`to_rgba8`](Self::to_rgba8), applying ISO 12232:2019 camera exposure calibration when `mode == ColorMode::PhysicalSensor`.
    pub fn to_rgba8_phys(
        &self,
        bg: [u8; 3],
        mode: ColorMode,
        exposure_ev: f32,
        phys_cam: &PhysicalCameraSettings,
    ) -> Vec<u8> {
        let mut out = vec![255u8; (self.width * self.height * 4) as usize];
        let spp = self.spp.max(1) as f32;
        let bgf = bg.map(|c| c as f32 / 255.0);
        let phys_gain = phys_cam.exposure_gain();
        let w = self.width;
        let h = self.height;
        out.par_chunks_mut(4).enumerate().for_each(|(i, px)| {
            let a = self.accum[4 * i + 3];
            // a shadow catcher's coverage is its shadow opacity, which a sample may estimate above 1
            let cov = (a / spp).clamp(0.0, 1.0);
            let mut c = bgf;
            if a > 0.0 {
                let l = [self.accum[4 * i] / a, self.accum[4 * i + 1] / a, self.accum[4 * i + 2] / a];
                let d = match mode {
                    ColorMode::Cinematic => agx(l, 2f32.powf(exposure_ev)),
                    ColorMode::PhysicalSensor => phys_pixel_srgb(l, i, w, h, phys_gain, phys_cam),
                    _ => l.map(linear_to_srgb),
                };
                c = [0, 1, 2].map(|k| cov * d[k] + (1.0 - cov) * bgf[k]);
            }
            for k in 0..3 {
                px[k] = (c[k].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            }
        });
        out
    }
}

impl PtRender {
    /// Scene-referred linear RGBA of the render, premultiplied: the mean of the `spp` samples, so `rgb` is the mean radiance of
    /// all samples (those that missed every surface contribute black) and `a` the fraction of samples whose camera ray hit
    /// geometry. This is the accumulator before the tone curve and the background; [`display_from_linear`] turns it into the
    /// display image.
    pub fn to_linear_rgba(&self) -> Vec<f32> {
        let k = 1.0 / self.spp.max(1) as f32;
        self.accum.iter().map(|v| v * k).collect()
    }
}

/// Display-encoded image of a premultiplied linear RGBA buffer ([`PtRender::to_linear_rgba`]): the tone curve of `mode`
/// (exposure `exposure_ev` in the cinematic mode) and the sRGB encoding on the mean radiance of the samples that hit, composited
/// over the background `bg` (sRGB) with the covered fraction of the pixel; RGBA as `f32` in 0..1 with alpha 1. For the same
/// render this is [`PtRender::to_rgba8`] before the quantization to 8 bits.
pub fn display_from_linear(lin: &[f32], bg: [u8; 3], mode: ColorMode, exposure_ev: f32) -> Vec<f32> {
    display_from_linear_phys(lin, bg, mode, exposure_ev, &PhysicalCameraSettings::default())
}

/// As [`display_from_linear`], applying ISO 12232:2019 camera exposure calibration when `mode == ColorMode::PhysicalSensor`.
pub fn display_from_linear_phys(
    lin: &[f32],
    bg: [u8; 3],
    mode: ColorMode,
    exposure_ev: f32,
    phys_cam: &PhysicalCameraSettings,
) -> Vec<f32> {
    display_from_linear_phys_sized(lin, (lin.len() / 4) as u32, 1, bg, mode, exposure_ev, phys_cam)
}

/// As [`display_from_linear_phys`], with explicit image dimensions so cos^4 vignetting matches [`PtRender::to_rgba8_phys`].
pub fn display_from_linear_phys_sized(
    lin: &[f32],
    width: u32,
    height: u32,
    bg: [u8; 3],
    mode: ColorMode,
    exposure_ev: f32,
    phys_cam: &PhysicalCameraSettings,
) -> Vec<f32> {
    let bgf = bg.map(|c| c as f32 / 255.0);
    let gain = phys_cam.exposure_gain();
    let mut out = vec![1.0f32; lin.len()];
    out.par_chunks_mut(4).zip(lin.par_chunks(4)).enumerate().for_each(|(i, (o, p))| {
        let cov = p[3].clamp(0.0, 1.0);
        let mut c = bgf;
        if cov > 0.0 {
            let l = [p[0] / cov, p[1] / cov, p[2] / cov];
            let d = match mode {
                ColorMode::Cinematic => agx(l, 2f32.powf(exposure_ev)),
                ColorMode::PhysicalSensor => phys_pixel_srgb(l, i, width, height, gain, phys_cam),
                _ => l.map(linear_to_srgb),
            };
            c = [0, 1, 2].map(|k| cov * d[k] + (1.0 - cov) * bgf[k]);
        }
        for k in 0..3 {
            o[k] = c[k].clamp(0.0, 1.0);
        }
    });
    out
}

/// First-hit auxiliary images of a render ([`PathTracer::render_aux`]), row by row from the top left. Pixels whose camera ray hit no
/// surface hold zero albedo and normal, an infinite depth and NaN as value.
pub struct PtAux {
    pub width: u32,
    pub height: u32,
    /// linear albedo of the first hit, `rgb` per pixel (1 on glass and emitters)
    pub albedo: Vec<f32>,
    /// shading normal of the first hit in world axes, `xyz` per pixel
    pub normal: Vec<f32>,
    /// distance from the camera to the first hit [m] (perspective: along the ray; orthographic: along the view axis)
    pub depth: Vec<f32>,
    /// colormap parameter of the field at the first hit (the position in the color range, 0..1; NaN where the surface is not
    /// colormapped)
    pub value: Vec<f32>,
}

impl PathTracer {
    /// The G-buffer of the first hit of every pixel: one sample through the pixel center (no jitter), data-faithful pipeline (so
    /// the colormapped surfaces are recognized), with the tracing tier of `tier`. The shading of the image is not affected: this
    /// is a separate pass of the live render path ([`encode_live`](Self::encode_live)).
    pub fn render_aux(&self, sc: &PtScene, cam: &PtCamera, opts: &PtOptions, tier: Tier) -> Result<PtAux, String> {
        let rd = &self.rd;
        let (w, h) = (cam.width.max(1), cam.height.max(1));
        let mut t = PtLiveTargets::new(rd, w, h)?;
        let o = PtOptions {
            spp: 1,
            max_depth: 1,
            jitter: false,
            mode: ColorMode::DataFaithful,
            live: true,
            spectral: false,
            ..opts.clone()
        };
        let mut enc = rd.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("pt aux") });
        self.encode_live(
            &mut enc,
            &mut t,
            &PtLiveFrame { scene: sc, camera: cam, opts: &o, tier, sample0: 0, spp: 1, gbuf_index: 0 },
            None,
        )?;
        rd.queue.submit([enc.finish()]);
        let bytes = read_buffer(rd, &t.gbuf[0], 64 * w as u64 * h as u64)?;
        let errors = rd.take_errors();
        if !errors.is_empty() {
            return Err(format!("device errors during the auxiliary render: {}", errors.join("; ")));
        }
        let g: Vec<f32> = bytemuck::pod_collect_to_vec(&bytes);
        let n = w as usize * h as usize;
        let radius = sc.space().radius as f32;
        let (mut albedo, mut normal) = (vec![0.0f32; 3 * n], vec![0.0f32; 3 * n]);
        let (mut depth, mut value) = (vec![f32::INFINITY; n], vec![f32::NAN; n]);
        for i in 0..n {
            let p = &g[16 * i..16 * i + 16];
            if p[7] < 0.0 || !p[7].is_finite() {
                continue;
            }
            let d = [p[0] - cam.o[0], p[1] - cam.o[1], p[2] - cam.o[2]];
            depth[i] = radius
                * if cam.ortho {
                    d[0] * cam.f[0] + d[1] * cam.f[1] + d[2] * cam.f[2]
                } else {
                    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
                };
            normal[3 * i..3 * i + 3].copy_from_slice(&p[4..7]);
            albedo[3 * i..3 * i + 3].copy_from_slice(&p[8..11]);
            if p[11] > 0.5 {
                value[i] = p[3];
            }
        }
        Ok(PtAux { width: w, height: h, albedo, normal, depth, value })
    }
}

use rayon::prelude::*;

/// Whether a material of `geom` needs the GGX tables or other features (for the sidecar).
pub fn feature_summary(geom: &PtGeometry) -> serde_json::Value {
    let kinds = |k: MaterialKind| geom.materials.iter().filter(|m| m.kind == k).count();
    serde_json::json!({
        "materials": geom.materials.len(),
        "pbr_materials": geom.materials.iter().filter(|m| m.specular && m.kind == MaterialKind::Standard).count(),
        "glass": kinds(MaterialKind::Glass),
        "emissive": kinds(MaterialKind::Emissive),
        "colormapped": geom.has_colormapped(),
        "volume": geom.volume.as_ref().map(|v| serde_json::json!({ "quantity": v.grid.name, "cells": v.grid.n, "range": v.range })),
        "absorbing_dielectrics": geom.materials.iter().filter(|m| m.kind == MaterialKind::Glass && m.absorption.iter().any(|a| *a > 0.0)).count(),
        "transmissive": geom.materials.iter().filter(|m| m.kind == MaterialKind::Standard && m.transmission > 0.0).count(),
        "emitting": geom.materials.iter().filter(|m| m.kind == MaterialKind::Standard && m.emission.iter().any(|e| *e > 0.0)).count(),
        "textured": geom.materials.iter().filter(|m| m.textured()).count(),
        "texture_layers": geom.textures.iter().map(|t| json_tex(t)).collect::<Vec<_>>(),
        "warnings": geom.warnings,
    })
}

fn json_tex(t: &pt_scene::TexImage) -> serde_json::Value {
    serde_json::json!({ "source": t.key, "size": t.size })
}
