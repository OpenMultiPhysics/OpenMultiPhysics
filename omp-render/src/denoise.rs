//! The real-time denoiser of the live renders: a temporal exponential moving average with reverse reprojection (Nehab et al.
//! 2007) followed by the edge-avoiding a-trous wavelet filter (Dammertz et al. 2010) with intra-frame spatial variance-guided
//! color stopping (Rousselle et al. 2013), as three compute kernels (`shaders/denoise_*.wgsl`) over the accumulation buffer and
//! G-buffer of [`super::pt`]:
//!
//! 1. `dn_temporal`: demodulates the frame (`S = L / albedo`, or the scalar `lum(L) / lum(albedo)` of a data-faithful colormapped
//!    surface), reprojects the history of the last frame (id, depth and normal tests) and blends it (exponential mean, running
//!    mean while the history is young).
//! 2. `dn_atrous` five times (steps 1, 2, 4, 8, 16): 5 x 5 B3 kernel with weights from position (distance to the tangent plane),
//!    normal, color (modulated by intra-frame 3x3 detrended spatial variance propagated across iterations and effective sample
//!    count `spp * history_length`) and the field value of the colormap.
//! 3. `dn_final`: `L = albedo * S` again, the view transform of the color mode, coverage as alpha, and the running mean over the
//!    jittered frames of a static view.
//!
//! There is no cross-frame variance or moment recursion: variance is estimated strictly intra-frame from 3x3 spatial patch
//! residuals. The albedo is never filtered: the legend colors and the band edges of a colormapped surface stay exact, and a field
//! value that changes between playback frames does not ghost (only shading history is reused). Everything is recorded into the
//! caller's command encoder; nothing is submitted, waited for or read back.

use super::device::RenderDevice;
use super::pt::PtCamera;
use super::util::{buffer_empty, with_error_scopes};
use bytemuck::{Pod, Zeroable};
use std::borrow::Cow;
use std::num::NonZeroU64;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

const COMMON: &str = include_str!("shaders/denoise_common.wgsl");
const TEMPORAL: &str = include_str!("shaders/denoise_temporal.wgsl");
const ATROUS: &str = include_str!("shaders/denoise_atrous.wgsl");
const FINAL: &str = concat!(include_str!("shaders/shading_common.wgsl"), "\n", include_str!("shaders/denoise_final.wgsl"));

/// No usable history (first frame, new scene, new size).
pub const FL_RESET: u32 = 1;
/// The camera and the scene did not change: the history is read at the same pixel.
pub const FL_STATIC: u32 = 2;
/// AgX view transform (else identity and the sRGB encoding).
pub const FL_CINEMATIC: u32 = 4;
/// Spatial filter (else the temporally accumulated shading is shown).
pub const FL_DENOISE: u32 = 8;
/// Running mean of the displayed frames (the jittered frames of a static view).
pub const FL_REFINE: u32 = 16;
/// With several samples per frame, pixels next to another surface show the mean of the samples (the antialiased edge).
pub const FL_EDGE_BYPASS: u32 = 32;
/// No demodulation (participating media): the radiance of the frame is shown.
pub const FL_RAW: u32 = 64;
/// ISO 12232:2019 physical camera exposure (bypasses AgX; `exposure_gain` carries the linear gain).
pub const FL_PHYSICAL: u32 = 128;
/// Shot + read noise overlay in physical sensor mode.
pub const FL_SENSOR_NOISE: u32 = 256;

/// Iterations of the a-trous filter.
pub const ATROUS_ITERATIONS: u32 = 5;
/// Reduced a-trous iterations during interactive camera movement.
pub const ATROUS_ITERATIONS_INTERACTIVE: u32 = 3;
/// Bytes of one parameter slot (a dynamic uniform offset: the minimum alignment of every adapter wgpu supports).
const SLOT: u64 = 256;
const PARAMS_BUF_SIZE: usize = SLOT as usize * (1 + ATROUS_ITERATIONS as usize);

static NEXT_DENOISER_ID: AtomicU64 = AtomicU64::new(1);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CamGpu {
    o: [f32; 4],
    f: [f32; 4],
    r: [f32; 4],
    u: [f32; 4],
    c: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ParamsGpu {
    dims: [u32; 4],
    cfg: [f32; 4],
    prm: [u32; 4],
    cur: CamGpu,
    prev: CamGpu,
}

const PARAMS_SIZE: u64 = std::mem::size_of::<ParamsGpu>() as u64;
const _: () = assert!(PARAMS_SIZE == 208);

fn cam_gpu(c: &PtCamera) -> CamGpu {
    CamGpu {
        o: [c.o[0], c.o[1], c.o[2], 0.0],
        f: [c.f[0], c.f[1], c.f[2], 0.0],
        r: [c.r[0], c.r[1], c.r[2], 0.0],
        u: [c.u[0], c.u[1], c.u[2], 0.0],
        c: [c.c[0], c.c[1], c.scale, if c.ortho { 1.0 } else { 0.0 }],
    }
}

/// Cached bind groups for one `(Denoiser, PtLiveTargets)` pairing across both ping-pong parities.
struct DenoiseBinds {
    denoiser_id: u64,
    temporal: [wgpu::BindGroup; 2],
    atrous: [[wgpu::BindGroup; 2]; 2],
    finish: [[wgpu::BindGroup; 2]; 2],
}

/// Buffers of the denoiser for images of one size: the history (two frames), the filter's ping-pong pair, the running mean and the
/// result. 96 bytes per pixel.
///
/// The cached bind groups assume this `DenoiseTargets` stays paired with the same [`DenoiseInput`] buffers (`accum`, `gbuf`);
/// call [`Self::clear_binds`] if pairing it with different input buffers.
pub struct DenoiseTargets {
    pub w: u32,
    pub h: u32,
    hs: [wgpu::Buffer; 2],
    atr: [wgpu::Buffer; 2],
    refine: wgpu::Buffer,
    /// the display-encoded, premultiplied RGBA image of the last [`Denoiser::encode`] (`vec4<f32>` per pixel)
    pub result: wgpu::Buffer,
    cap_px: u64,
    binds: Mutex<Option<DenoiseBinds>>,
}

impl DenoiseTargets {
    /// Drops cached bind groups so they are rebuilt on the next [`Denoiser::encode`].
    pub fn clear_binds(&mut self) {
        if let Ok(mut g) = self.binds.lock() {
            *g = None;
        }
    }

    /// Uses the buffers for an image of `w` x `h` pixels (at most the pixels they were created for); the history is not valid
    /// afterwards (the next frame is a `FL_RESET` one). False when it does not fit.
    pub fn set_size(&mut self, w: u32, h: u32) -> bool {
        let (w, h) = (w.max(1), h.max(1));
        if w as u64 * h as u64 > self.cap_px {
            return false;
        }
        self.w = w;
        self.h = h;
        true
    }

    pub fn new(rd: &RenderDevice, w: u32, h: u32) -> Result<Self, String> {
        let (w, h) = (w.max(1), h.max(1));
        let px = w as u64 * h as u64;
        let max = rd.caps.limits.max_storage_buffer_binding_size.min(rd.caps.limits.max_buffer_size);
        if 16 * px > max {
            return Err(format!(
                "denoiser: {w} x {h} pixels ({} B per buffer) exceed the storage binding limit of {max} B",
                16 * px
            ));
        }
        let rw = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        let mk = |label: &str, bpp: u64| buffer_empty(rd, label, rw, bpp * px);
        Ok(DenoiseTargets {
            w,
            h,
            hs: [mk("dn hist s 0", 16), mk("dn hist s 1", 16)],
            atr: [mk("dn atrous 0", 16), mk("dn atrous 1", 16)],
            refine: mk("dn refine", 16),
            result: mk("dn result", 16),
            cap_px: px,
            binds: Mutex::new(None),
        })
    }
}

struct Kernel {
    bgl: wgpu::BindGroupLayout,
    pipe: wgpu::ComputePipeline,
}

fn storage(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn params_entry() -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding: 0,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: true,
            min_binding_size: NonZeroU64::new(PARAMS_SIZE),
        },
        count: None,
    }
}

impl Kernel {
    fn new(
        rd: &RenderDevice,
        label: &str,
        kernel_src: &str,
        entry: &str,
        storage_ro: &[bool],
    ) -> Result<Kernel, String> {
        let mut entries = vec![params_entry()];
        entries.extend(storage_ro.iter().enumerate().map(|(k, ro)| storage(k as u32 + 1, *ro)));
        let source = format!("{COMMON}\n{kernel_src}");
        with_error_scopes(rd, || {
            let bgl = rd
                .device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries: &entries });
            let layout = rd.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
            let module = rd.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(Cow::Owned(source)),
            });
            let pipe = rd.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            });
            Kernel { bgl, pipe }
        })
        .map_err(|e| format!("{label}: {e}"))
    }

    fn bind(&self, rd: &RenderDevice, params: &wgpu::Buffer, buffers: &[&wgpu::Buffer]) -> wgpu::BindGroup {
        let mut entries = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: params,
                offset: 0,
                size: NonZeroU64::new(PARAMS_SIZE),
            }),
        }];
        entries.extend(
            buffers
                .iter()
                .enumerate()
                .map(|(k, b)| wgpu::BindGroupEntry { binding: k as u32 + 1, resource: b.as_entire_binding() }),
        );
        rd.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("denoise"),
            layout: &self.bgl,
            entries: &entries,
        })
    }
}

/// The buffers the denoiser reads (written by [`super::pt::PathTracer::encode_live`]).
pub struct DenoiseInput<'a> {
    pub accum: &'a wgpu::Buffer,
    /// G-buffer of this frame and of the last one
    pub gbuf: [&'a wgpu::Buffer; 2],
}

/// One frame of the denoiser (4 `vec4<f32>` per pixel in `gbuf`).
pub struct DenoiseFrame<'a> {
    pub w: u32,
    pub h: u32,
    /// samples per pixel in the accumulation buffer of this frame
    pub spp: u32,
    /// `FL_*` bits
    pub flags: u32,
    /// smallest weight of the new frame in the history (0.2 while the view moves; 1 / history_cap for a static one)
    pub alpha_min: f32,
    /// longest history [frames]
    pub history_cap: f32,
    pub exposure_ev: f32,
    /// linear exposure gain for `FL_PHYSICAL` (ISO 12232:2019 calibration)
    pub physical_gain: f32,
    /// optical cos^4 vignetting strength in `[0, 1]` for `FL_PHYSICAL`
    pub vignetting: f32,
    /// frames already in the running mean (`FL_REFINE`; 0 starts it)
    pub refine_count: u32,
    pub cur: &'a PtCamera,
    pub prev: &'a PtCamera,
    /// 0 or 1: the history and G-buffer slot of this frame (the other one holds the last frame's)
    pub parity: usize,
    /// When true (interactive camera drag), runs [`ATROUS_ITERATIONS_INTERACTIVE`] instead of [`ATROUS_ITERATIONS`].
    pub interacting: bool,
}

/// The pipelines of the three kernels.
pub struct Denoiser {
    id: u64,
    temporal: Kernel,
    atrous: Kernel,
    finish: Kernel,
    params: wgpu::Buffer,
    pub compile_ms: f64,
}

impl Denoiser {
    pub fn new(rd: &RenderDevice) -> Result<Self, String> {
        let t0 = std::time::Instant::now();
        // temporal: accum, gcur, gprev, hs_prev (read), hs_out, atr_out (write)
        let temporal =
            Kernel::new(rd, "denoise temporal", TEMPORAL, "dn_temporal", &[true, true, true, true, false, false])?;
        // atrous: gb, inp (read), outp (write)
        let atrous = Kernel::new(rd, "denoise atrous", ATROUS, "dn_atrous", &[true, true, false])?;
        // final: accum, gb, atr, hs (read), refine, fin (read-write)
        let finish = Kernel::new(rd, "denoise final", FINAL, "dn_final", &[true, true, true, true, false, false])?;
        let params = rd.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("denoise params"),
            size: PARAMS_BUF_SIZE as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Ok(Denoiser {
            id: NEXT_DENOISER_ID.fetch_add(1, Ordering::Relaxed),
            temporal,
            atrous,
            finish,
            params,
            compile_ms: t0.elapsed().as_secs_f64() * 1e3,
        })
    }

    fn build_binds(&self, rd: &RenderDevice, t: &DenoiseTargets, input: &DenoiseInput, cur: usize) -> DenoiseBinds {
        let (gb0, gb1) = if cur == 0 { (input.gbuf[0], input.gbuf[1]) } else { (input.gbuf[1], input.gbuf[0]) };
        let g = |p: usize| if p == 0 { (gb0, gb1) } else { (gb1, gb0) };
        let make_t = |p: usize| {
            let (gc, gp) = g(p);
            self.temporal.bind(rd, &self.params, &[input.accum, gc, gp, &t.hs[1 - p], &t.hs[p], &t.atr[0]])
        };
        let make_a = |p: usize, src: usize| {
            let (gc, _) = g(p);
            self.atrous.bind(rd, &self.params, &[gc, &t.atr[src], &t.atr[1 - src]])
        };
        let make_f = |p: usize, src: usize| {
            let (gc, _) = g(p);
            self.finish.bind(rd, &self.params, &[input.accum, gc, &t.atr[src], &t.hs[p], &t.refine, &t.result])
        };
        DenoiseBinds {
            denoiser_id: self.id,
            temporal: [make_t(0), make_t(1)],
            atrous: [[make_a(0, 0), make_a(0, 1)], [make_a(1, 0), make_a(1, 1)]],
            finish: [[make_f(0, 0), make_f(0, 1)], [make_f(1, 0), make_f(1, 1)]],
        }
    }

    /// Records the temporal pass, the filter iterations (with `FL_DENOISE`) and the final pass into `enc` as a single compute pass;
    /// the image is in `t.result`. `ts_end` is a timestamp write of the pass end.
    pub fn encode(
        &self,
        rd: &RenderDevice,
        enc: &mut wgpu::CommandEncoder,
        t: &DenoiseTargets,
        input: &DenoiseInput,
        f: &DenoiseFrame,
        ts_end: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) -> Result<(), String> {
        if t.w != f.w || t.h != f.h {
            return Err(format!("denoiser: the buffers are {} x {} but the frame is {} x {}", t.w, t.h, f.w, f.h));
        }
        let cur = f.parity.min(1);
        let gain = if f.flags & FL_PHYSICAL != 0 { f.physical_gain } else { 2f32.powf(f.exposure_ev) };
        let base = ParamsGpu {
            dims: [f.w, f.h, f.spp.max(1), f.flags],
            cfg: [
                f.alpha_min.clamp(1e-4, 1.0),
                f.history_cap.max(1.0),
                gain,
                f.refine_count as f32,
            ],
            prm: [0, f.vignetting.clamp(0.0, 1.0).to_bits(), 0, 0],
            cur: cam_gpu(f.cur),
            prev: cam_gpu(f.prev),
        };
        let denoise = f.flags & FL_DENOISE != 0 && f.flags & FL_RAW == 0;
        let iters = if !denoise {
            0
        } else if f.interacting {
            ATROUS_ITERATIONS_INTERACTIVE.min(ATROUS_ITERATIONS)
        } else {
            ATROUS_ITERATIONS
        };
        let mut bytes = [0u8; PARAMS_BUF_SIZE];
        for k in 0..=iters {
            let mut p = base;
            p.prm[0] = k.saturating_sub(1);
            let off = k as usize * SLOT as usize;
            bytes[off..off + PARAMS_SIZE as usize].copy_from_slice(bytemuck::bytes_of(&p));
        }
        let write_len = SLOT as usize * (1 + iters as usize);
        rd.queue.write_buffer(&self.params, 0, &bytes[..write_len]);
        let (gx, gy) = (f.w.div_ceil(8), f.h.div_ceil(8));
        let filtered = if denoise { (iters % 2) as usize } else { 0 };

        let mut cache = t.binds.lock().unwrap_or_else(|e| e.into_inner());
        if cache.as_ref().is_none_or(|b| b.denoiser_id != self.id) {
            *cache = Some(self.build_binds(rd, t, input, cur));
        }
        let binds = cache.as_ref().ok_or("denoiser: missing cached bind groups")?;

        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("denoise"),
            timestamp_writes: ts_end,
        });
        pass.set_pipeline(&self.temporal.pipe);
        pass.set_bind_group(0, &binds.temporal[cur], &[0]);
        pass.dispatch_workgroups(gx, gy, 1);
        if denoise {
            pass.set_pipeline(&self.atrous.pipe);
            for k in 0..iters {
                pass.set_bind_group(0, &binds.atrous[cur][(k % 2) as usize], &[(k + 1) * SLOT as u32]);
                pass.dispatch_workgroups(gx, gy, 1);
            }
        }
        pass.set_pipeline(&self.finish.pipe);
        pass.set_bind_group(0, &binds.finish[cur][filtered], &[0]);
        pass.dispatch_workgroups(gx, gy, 1);
        Ok(())
    }
}
