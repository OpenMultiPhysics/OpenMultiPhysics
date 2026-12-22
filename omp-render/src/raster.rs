//! GPU raster of a [`RenderScene`] the triangles go to the device in world space (relative to the eye, so
//! f32 keeps its precision) and are projected and shaded there, with the same multisampled target, reversed floating-point
//! depth and ID pass as the 3D viewer (`app/view3d_gpu.rs`), so picking keeps working. The CPU projection of
//! [`project`](super::project) stays for the `glow` renderer, for errors, and for the spheres and line segments of the scene
//! (a projection per primitive, cheap), which are drawn as impostors by the viewer's own shaders.
//!
//! [`GpuRaster::render`] returns the same [`Raster`] as [`cpu_raster::rasterize`](super::cpu_raster::rasterize), so
//! `render::export` can use it for the `raster` preset ([`GpuRasterBackend`], [`raster_backend`]).
//!
//! Differences to the software rasterizer: multisampling (4x when the adapter supports it) instead of the edge
//! supersampling; normals are interpolated to the fragment shader for per-pixel linear studio PBR shading with AgX
//! highlight roll-off (neutral linear shading for colormapped scalar fields) and per-pixel colormap lookup instead of
//! baked per-vertex colors; the near plane is the GPU's (1e-5) and not 0.02; no overlay markers (neither does the CPU
//! rasterizer).

use super::cpu_raster::{PickBuffer, Raster};
use super::device::RenderDevice;
use super::export::{BackendImage, CpuRaster, StillBackend, StillRequest};
use super::geom::lut_of;
use super::project::{Cam, project};
use super::scene::{BG_ID, RenderScene, WorldTri};
use super::util::with_error_scopes;
use bytemuck::{Pod, Zeroable};
use ecolor::Color32;
use emath::Pos2;
use rayon::prelude::*;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const SHADER: &str = concat!(include_str!("shaders/shading_common.wgsl"), "\n", include_str!("shaders/geom_raster.wgsl"));
/// Color target: gamma-encoded 8-bit (blending in gamma space, as the software renderer).
const COLOR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
/// Picking target: component id and camera depth (f32 bits).
const ID: wgpu::TextureFormat = wgpu::TextureFormat::Rg32Uint;
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// Near distance of the reversed depth mapping depth = NEAR_Z / z (no far plane).
const NEAR_Z: f32 = 1e-5;

/// Uniform block of the shader (`U` in `geom_raster.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniforms {
    size: [f32; 2],
    center: [f32; 2],
    light: [f32; 4],
    l_fill: [f32; 4],
    l_rim: [f32; 4],
    axr: [f32; 4],
    axu: [f32; 4],
    axf: [f32; 4],
    focal: f32,
    near: f32,
    px: f32,
    ortho_scale: f32,
    ortho_inv_far: f32,
    pad: [f32; 3],
}

const _: () = assert!(std::mem::size_of::<Uniforms>() == 144);

/// Triangle vertex: world position relative to the eye, normal, color, field value (NaN: none), component, metallic and
/// roughness (metallic < 0: plain diffuse), flags (1: shaded).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TriV {
    p: [f32; 3],
    n: [f32; 3],
    c: [u8; 4],
    val: f32,
    id: u32,
    mat: [f32; 2],
    flags: u32,
}

/// Sphere instance: center (camera coordinates) and radius, body axes, screen bounds, octant colors.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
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

/// Line segment instance: ends (pixels), camera depths, half width (pixels), color, pick id.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SegI {
    ab: [f32; 4],
    z: [f32; 2],
    r: f32,
    c: [u8; 4],
    id: u32,
}

struct Pipes {
    tri: wgpu::RenderPipeline,
    tri_a: wgpu::RenderPipeline,
    tri_id: wgpu::RenderPipeline,
    sph: wgpu::RenderPipeline,
    sph_id: wgpu::RenderPipeline,
    seg: wgpu::RenderPipeline,
    seg_id: wgpu::RenderPipeline,
}

/// A vertex / instance buffer that grows as needed.
#[derive(Default)]
struct Buf {
    buf: Option<wgpu::Buffer>,
    cap: u64,
}

impl Buf {
    fn upload(&mut self, rd: &RenderDevice, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        let n = data.len() as u64;
        if self.buf.is_none() || self.cap < n {
            let cap = n.next_power_of_two().max(4096);
            self.buf = Some(rd.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("raster"),
                size: cap,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.cap = cap;
        }
        if let Some(b) = &self.buf {
            rd.queue.write_buffer(b, 0, data);
        }
    }
}

/// Render targets of one size.
struct Targets {
    w: u32,
    h: u32,
    color_ms: Option<wgpu::TextureView>,
    color: wgpu::Texture,
    color_view: wgpu::TextureView,
    depth: wgpu::TextureView,
    id: wgpu::Texture,
    id_view: wgpu::TextureView,
    depth1: wgpu::TextureView,
}

impl Targets {
    fn new(rd: &RenderDevice, w: u32, h: u32, samples: u32) -> Self {
        let size = wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 };
        let tex = |label: &str, format: wgpu::TextureFormat, samples: u32, usage: wgpu::TextureUsages| {
            rd.device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size,
                mip_level_count: 1,
                sample_count: samples,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        let att = wgpu::TextureUsages::RENDER_ATTACHMENT;
        let color =
            tex("raster color", COLOR, 1, att | wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::TEXTURE_BINDING);
        let color_view = color.create_view(&Default::default());
        let color_ms =
            (samples > 1).then(|| tex("raster color ms", COLOR, samples, att).create_view(&Default::default()));
        let depth = tex("raster depth", DEPTH, samples, att).create_view(&Default::default());
        let id = tex("raster pick", ID, 1, att | wgpu::TextureUsages::COPY_SRC);
        let id_view = id.create_view(&Default::default());
        let depth1 = tex("raster pick depth", DEPTH, 1, att).create_view(&Default::default());
        Targets { w, h, color_ms, color, color_view, depth, id, id_view, depth1 }
    }
}

/// What one render did, with its timings.
pub struct GpuRasterOut {
    pub raster: Raster,
    /// vertex data of the triangles, projection of spheres and segments, upload [ms]
    pub prepare_ms: f64,
    /// encode, submit, wait [ms]
    pub gpu_ms: f64,
    /// copy to the host [ms]
    pub readback_ms: f64,
    pub triangles: usize,
    pub spheres: usize,
    pub segments: usize,
    pub samples: u32,
}

/// The GPU raster of one device: pipelines, buffers and targets are kept between frames.
pub struct GpuRaster {
    samples: u32,
    bind: wgpu::BindGroup,
    ubuf: wgpu::Buffer,
    lut: wgpu::Buffer,
    last_cmap: Option<Option<wbm::render::Colormap>>,
    pipes: Pipes,
    tri: Buf,
    sph: Buf,
    seg: Buf,
    targets: Option<Targets>,
}

impl GpuRaster {
    pub fn new(rd: &RenderDevice) -> Result<Self, String> {
        let ms4 = |f: wgpu::TextureFormat| rd.adapter.get_texture_format_features(f).flags.sample_count_supported(4);
        let samples = if ms4(COLOR) && ms4(DEPTH) && std::env::var_os("OMP_RASTER_NO_MSAA").is_none() { 4 } else { 1 };
        let dev = &rd.device;
        let (pipes, bgl) = with_error_scopes(rd, || {
            let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("geom_raster"), source: wgpu::ShaderSource::Wgsl(SHADER.into()) });
            let uniform = |binding: u32, visibility: wgpu::ShaderStages| wgpu::BindGroupLayoutEntry {
                binding,
                visibility,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            };
            let bgl = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("raster"), entries: &[uniform(0, wgpu::ShaderStages::VERTEX_FRAGMENT), uniform(1, wgpu::ShaderStages::FRAGMENT)] });
            let pl = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("raster"), bind_group_layouts: &[Some(&bgl)], immediate_size: 0 });
            let tri_attr = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Unorm8x4, 3 => Float32, 4 => Uint32, 5 => Float32x2, 6 => Uint32];
            let sph_attr = wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x3, 2 => Float32x3, 3 => Float32x3, 4 => Float32x4, 5 => Unorm8x4, 6 => Unorm8x4, 7 => Uint32];
            let seg_attr = wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x2, 2 => Float32, 3 => Unorm8x4, 4 => Uint32];
            let tri_buf = wgpu::VertexBufferLayout { array_stride: std::mem::size_of::<TriV>() as u64, step_mode: wgpu::VertexStepMode::Vertex, attributes: &tri_attr };
            let sph_buf = wgpu::VertexBufferLayout { array_stride: std::mem::size_of::<SphI>() as u64, step_mode: wgpu::VertexStepMode::Instance, attributes: &sph_attr };
            let seg_buf = wgpu::VertexBufferLayout { array_stride: std::mem::size_of::<SegI>() as u64, step_mode: wgpu::VertexStepMode::Instance, attributes: &seg_attr };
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
                    vertex: wgpu::VertexState { module: &module, entry_point: Some(p.vs), compilation_options: Default::default(), buffers: &[Some(p.buf.clone())] },
                    primitive: wgpu::PrimitiveState::default(),
                    depth_stencil: Some(wgpu::DepthStencilState { format: DEPTH, depth_write_enabled: Some(p.write), depth_compare: Some(p.cmp), stencil: Default::default(), bias: Default::default() }),
                    multisample: wgpu::MultisampleState { count: p.samples, ..Default::default() },
                    fragment: Some(wgpu::FragmentState {
                        module: &module,
                        entry_point: Some(p.fs),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::ColorTargetState { format: p.format, blend: p.blend, write_mask: wgpu::ColorWrites::ALL })],
                    }),
                    multiview_mask: None,
                    cache: None,
                })
            };
            use wgpu::CompareFunction::{Greater, GreaterEqual};
            let pipes = Pipes {
                tri: make(P { vs: "tri_vs", fs: "tri_fs", buf: &tri_buf, format: COLOR, blend: None, samples, write: true, cmp: Greater }),
                tri_a: make(P { vs: "tri_vs", fs: "tri_a_fs", buf: &tri_buf, format: COLOR, blend: Some(wgpu::BlendState::ALPHA_BLENDING), samples, write: false, cmp: Greater }),
                tri_id: make(P { vs: "tri_vs", fs: "tri_id_fs", buf: &tri_buf, format: ID, blend: None, samples: 1, write: true, cmp: Greater }),
                sph: make(P { vs: "sph_vs", fs: "sph_fs", buf: &sph_buf, format: COLOR, blend: None, samples, write: true, cmp: Greater }),
                sph_id: make(P { vs: "sph_vs", fs: "sph_id_fs", buf: &sph_buf, format: ID, blend: None, samples: 1, write: true, cmp: Greater }),
                seg: make(P { vs: "seg_vs", fs: "seg_fs", buf: &seg_buf, format: COLOR, blend: Some(wgpu::BlendState::ALPHA_BLENDING), samples, write: false, cmp: GreaterEqual }),
                seg_id: make(P { vs: "seg_id_vs", fs: "seg_id_fs", buf: &seg_buf, format: ID, blend: None, samples: 1, write: true, cmp: GreaterEqual }),
            };
            (pipes, bgl)
        })
        .map_err(|e| format!("geom_raster.wgsl: {e}"))?;
        let ubuf = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("raster uniforms"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let lut = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("raster colormap"),
            size: 256 * 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("raster"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: lut.as_entire_binding() },
            ],
        });
        Ok(Self {
            samples,
            bind,
            ubuf,
            lut,
            last_cmap: None,
            pipes,
            tri: Buf::default(),
            sph: Buf::default(),
            seg: Buf::default(),
            targets: None,
        })
    }

    /// Samples per pixel of the color target.
    pub fn samples(&self) -> u32 {
        self.samples
    }

    /// Builds the vertex data of `scene` for `cam`, uploads it, writes the uniforms and (re)creates the targets for `w` x `h` pixels.
    fn prepare_frame(
        &mut self,
        rd: &RenderDevice,
        scene: &RenderScene,
        cam: &Cam,
        w: usize,
        h: usize,
    ) -> Result<Prep, String> {
        let lim = rd.device.limits().max_texture_dimension_2d as usize;
        if w == 0 || h == 0 || w > lim || h > lim {
            return Err(format!("image size {w}x{h} outside 1..{lim}"));
        }
        let t0 = Instant::now();
        let eye = cam.eye;
        // triangles: opaque first, then the translucent ones far to near so that overlapping slices blend in order
        let vertices = |blend: bool| -> Vec<TriV> {
            scene
                .tris
                .par_iter()
                .filter(|t| t.blend == blend)
                .flat_map_iter(|t| (0..3).map(move |k| tri_vertex(t, k, eye, blend)))
                .collect()
        };
        let mut tris = vertices(false);
        let n_opaque = tris.len();
        let fwd = cam.f.map(|v| v as f32);
        let depth_sum =
            |t: &[TriV; 3]| -> f32 { t.iter().map(|v| v.p[0] * fwd[0] + v.p[1] * fwd[1] + v.p[2] * fwd[2]).sum() };
        let mut blended: Vec<[TriV; 3]> = vertices(true).chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
        blended.sort_by(|a, b| depth_sum(b).total_cmp(&depth_sum(a)));
        tris.extend(blended.iter().flatten().copied());
        let n_blend = tris.len() - n_opaque;
        // spheres and segments are projected on the CPU (one cheap projection each), the triangles are not
        let mut prim = RenderScene::new(cam, false, None);
        prim.spheres = scene.spheres.clone();
        prim.segs = scene.segs.clone();
        let proj = project(&prim, cam);
        let rgb = |c: [f32; 3]| {
            [c[0].clamp(0.0, 255.0) as u8, c[1].clamp(0.0, 255.0) as u8, c[2].clamp(0.0, 255.0) as u8, 255]
        };
        let sph: Vec<SphI> = proj
            .spheres
            .par_iter()
            .map(|s| SphI {
                c: [s.c[0], s.c[1], s.c[2], s.r],
                ax: s.axes[0],
                ay: s.axes[1],
                az: s.axes[2],
                b: [s.bounds.min.x, s.bounds.min.y, s.bounds.max.x, s.bounds.max.y],
                c0: rgb(s.colors[0]),
                c1: rgb(s.colors[1]),
                id: s.comp,
            })
            .collect();
        let seg: Vec<SegI> = proj
            .segs
            .par_iter()
            .map(|s| SegI {
                ab: [s.a.x, s.a.y, s.b.x, s.b.y],
                z: [s.za.max(1e-6), s.zb.max(1e-6)],
                r: s.r.max(0.5),
                c: s.rgba,
                id: s.id,
            })
            .collect();
        self.tri.upload(rd, bytemuck::cast_slice(&tris));
        self.sph.upload(rd, bytemuck::cast_slice(&sph));
        self.seg.upload(rd, bytemuck::cast_slice(&seg));
        let norm3 = |v: [f32; 3]| -> [f32; 4] {
            let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            if l > 1e-6 { [v[0] / l, v[1] / l, v[2] / l, 0.0] } else { [0.0, 0.0, 1.0, 0.0] }
        };
        let light = [cam.r, cam.u, cam.f]
            .map(|a| (a[0] * scene.light[0] + a[1] * scene.light[1] + a[2] * scene.light[2]) as f32);
        let axis = |a: [f64; 3]| [a[0] as f32, a[1] as f32, a[2] as f32, 0.0];
        let un = Uniforms {
            size: [w as f32, h as f32],
            center: [cam.c.x, cam.c.y],
            light: norm3(light),
            l_fill: norm3([0.72, -0.12, -0.68]),
            l_rim: norm3([0.42, 0.68, 0.60]),
            axr: axis(cam.r),
            axu: axis(cam.u),
            axf: axis(cam.f),
            focal: cam.focal as f32,
            near: NEAR_Z,
            px: 1.0,
            ortho_scale: if cam.ortho { cam.ortho_scale as f32 } else { 0.0 },
            ortho_inv_far: if cam.ortho { cam.ortho_inv_far as f32 } else { 0.0 },
            pad: [0.0; 3],
        };
        rd.queue.write_buffer(&self.ubuf, 0, bytemuck::bytes_of(&un));
        if self.last_cmap != Some(scene.cmap) {
            rd.queue.write_buffer(&self.lut, 0, bytemuck::cast_slice(&lut_of(scene.cmap)));
            self.last_cmap = Some(scene.cmap);
        }
        if self.targets.as_ref().is_none_or(|t| t.w != w as u32 || t.h != h as u32) {
            self.targets = Some(Targets::new(rd, w as u32, h as u32, self.samples));
        }
        let prepare_ms = t0.elapsed().as_secs_f64() * 1e3;
        Ok(Prep {
            n_opaque: n_opaque as u32,
            n_blend: n_blend as u32,
            n_sph: sph.len() as u32,
            n_seg: seg.len() as u32,
            prepare_ms,
        })
    }

    /// Renders `scene` as seen by `cam` into an image of `w` x `h` pixels (the viewport of `cam` is in pixels, origin at the
    /// top left of the image); with `pick` also the component and inverse depth of the surface at each pixel.
    pub fn render(
        &mut self,
        rd: &RenderDevice,
        scene: &RenderScene,
        cam: &Cam,
        bg: Color32,
        w: usize,
        h: usize,
        pick: bool,
    ) -> Result<GpuRasterOut, String> {
        let prep = self.prepare_frame(rd, scene, cam, w, h)?;
        let prepare_ms = prep.prepare_ms;
        let t1 = Instant::now();
        let t = self.targets.as_ref().ok_or("no render target")?;
        let mut enc = rd.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("raster") });
        let clear =
            wgpu::Color { r: bg.r() as f64 / 255.0, g: bg.g() as f64 / 255.0, b: bg.b() as f64 / 255.0, a: 1.0 };
        self.encode_color(&mut enc, t, &prep, clear);
        if pick {
            self.encode_id(&mut enc, t, &prep);
        }
        let (cw, ch) = (w as u32, h as u32);
        let color_rb = Readback::new(rd, 4, cw, ch);
        color_rb.copy(&mut enc, &t.color, cw, ch);
        let id_rb = pick.then(|| Readback::new(rd, 8, cw, ch));
        if let Some(rb) = &id_rb {
            rb.copy(&mut enc, &t.id, cw, ch);
        }
        rd.queue.submit([enc.finish()]);
        let color_map = color_rb.map();
        let id_map = id_rb.as_ref().map(Readback::map);
        rd.wait_timeout(Duration::from_secs(15))?;
        let gpu_ms = t1.elapsed().as_secs_f64() * 1e3;

        let t2 = Instant::now();
        let color_bytes = color_rb.finish(color_map)?;
        let pixels: Vec<Color32> = color_bytes.chunks_exact(4).map(|p| Color32::from_rgb(p[0], p[1], p[2])).collect();
        let pick_buf = match (&id_rb, id_map) {
            (Some(rb), Some(m)) => {
                let bytes = rb.finish(m)?;
                let words: Vec<u32> = bytemuck::pod_collect_to_vec(&bytes);
                let ids: Vec<u32> = words.chunks_exact(2).map(|p| p[0]).collect();
                let inv_z: Vec<f32> = words
                    .chunks_exact(2)
                    .map(|p| if p[0] == BG_ID { 0.0 } else { 1.0 / f32::from_bits(p[1]).max(1e-9) })
                    .collect();
                Some(PickBuffer { w, h, scale: 1.0, origin: Pos2::ZERO, ids, inv_z })
            }
            _ => None,
        };
        let readback_ms = t2.elapsed().as_secs_f64() * 1e3;
        if let Some(e) = rd.take_errors().into_iter().next() {
            return Err(format!("device error: {e}"));
        }
        Ok(GpuRasterOut {
            raster: Raster { w, h, pixels, pick: pick_buf },
            prepare_ms,
            gpu_ms,
            readback_ms,
            triangles: scene.tris.len(),
            spheres: prep.n_sph as usize,
            segments: prep.n_seg as usize,
            samples: self.samples,
        })
    }

    /// The color pass: opaque triangles, spheres, translucent triangles, segments into the multisampled target, resolved into the color texture.
    fn encode_color(&self, enc: &mut wgpu::CommandEncoder, t: &Targets, p: &Prep, clear: wgpu::Color) {
        let (view, resolve) = match &t.color_ms {
            Some(ms) => (ms, Some(&t.color_view)),
            None => (&t.color_view, None),
        };
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("raster"),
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
        pass.set_bind_group(0, &self.bind, &[]);
        draw(&mut pass, &self.pipes.tri, &self.tri, 0..p.n_opaque, false);
        draw(&mut pass, &self.pipes.sph, &self.sph, 0..p.n_sph, true);
        if p.n_blend > 0 {
            draw(&mut pass, &self.pipes.tri_a, &self.tri, p.n_opaque..p.n_opaque + p.n_blend, false);
        }
        draw(&mut pass, &self.pipes.seg, &self.seg, 0..p.n_seg, true);
    }

    /// The ID pass (component and camera depth per pixel, no multisampling).
    fn encode_id(&self, enc: &mut wgpu::CommandEncoder, t: &Targets, p: &Prep) {
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("raster pick"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &t.id_view,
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
        pass.set_bind_group(0, &self.bind, &[]);
        draw(&mut pass, &self.pipes.tri_id, &self.tri, 0..p.n_opaque, false);
        draw(&mut pass, &self.pipes.sph_id, &self.sph, 0..p.n_sph, true);
        draw(&mut pass, &self.pipes.seg_id, &self.seg, 0..p.n_seg, true);
    }

    /// Records a frame for the live view without submitting, waiting or reading anything back: the scene is drawn over a transparent
    /// background into [`color_view`](Self::color_view) (premultiplied alpha, gamma-encoded `Rgba8Unorm`, the covered pixels have alpha 1).
    /// Returns the CPU time of the vertex data [ms].
    pub fn record_live(
        &mut self,
        rd: &RenderDevice,
        enc: &mut wgpu::CommandEncoder,
        scene: &RenderScene,
        cam: &Cam,
        w: usize,
        h: usize,
    ) -> Result<f64, String> {
        let prep = self.prepare_frame(rd, scene, cam, w, h)?;
        let t = self.targets.as_ref().ok_or("no render target")?;
        self.encode_color(enc, t, &prep, wgpu::Color::TRANSPARENT);
        Ok(prep.prepare_ms)
    }

    /// The resolved color of the last [`record_live`](Self::record_live) (a `Rgba8Unorm` texture view that can be sampled).
    pub fn color_view(&self) -> Option<&wgpu::TextureView> {
        self.targets.as_ref().map(|t| &t.color_view)
    }

    /// The component id at pixel (`x`, `y`) of the view of `cam` (`w` x `h` pixels) by an ID pass of its own; `None` on the background
    /// or outside the image. Blocks until the GPU is done: for a click, not for every frame.
    pub fn pick_pixel(
        &mut self,
        rd: &RenderDevice,
        scene: &RenderScene,
        cam: &Cam,
        w: usize,
        h: usize,
        x: u32,
        y: u32,
    ) -> Result<Option<u32>, String> {
        if x as usize >= w || y as usize >= h {
            return Ok(None);
        }
        let prep = self.prepare_frame(rd, scene, cam, w, h)?;
        let t = self.targets.as_ref().ok_or("no render target")?;
        let mut enc =
            rd.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("raster pick pixel") });
        self.encode_id(&mut enc, t, &prep);
        // one texel (8 bytes) into a buffer: the row pitch of a copy is padded to 256 bytes
        let staging = rd.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("raster pick texel"),
            size: 256,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &t.id,
                mip_level: 0,
                origin: wgpu::Origin3d { x, y, z: 0 },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: Some(1) },
            },
            wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
        );
        rd.queue.submit([enc.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        rd.wait_timeout(Duration::from_secs(2))?;
        let mapped = match rx.try_recv() {
            Ok(r) => r,
            Err(std::sync::mpsc::TryRecvError::Empty) => {
                let _ = rd.device.poll(wgpu::PollType::Poll);
                rx.recv_timeout(Duration::from_secs(2)).map_err(|e| format!("map callback timed out: {e}"))?
            }
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                return Err("map callback lost: channel disconnected".to_string());
            }
        };
        mapped.map_err(|e| format!("map_async: {e}"))?;
        let id = {
            let view = staging.slice(..).get_mapped_range().map_err(|e| format!("get_mapped_range: {e}"))?;
            u32::from_le_bytes([view[0], view[1], view[2], view[3]])
        };
        staging.unmap();
        Ok((id != BG_ID).then_some(id))
    }
}

/// What [`GpuRaster::prepare_frame`] put on the device.
struct Prep {
    n_opaque: u32,
    n_blend: u32,
    n_sph: u32,
    n_seg: u32,
    prepare_ms: f64,
}

fn tri_vertex(t: &WorldTri, k: usize, eye: [f64; 3], blend: bool) -> TriV {
    let p = [0, 1, 2].map(|a| (t.v[k][a] - eye[a]) as f32);
    let n = if t.shade { t.n[k].map(|c| c as f32) } else { [0.0; 3] };
    let [r, g, b, a] = t.col[k].to_srgba_unmultiplied();
    let (m, ro) = t.mat.unwrap_or((-1.0, 0.0));
    TriV {
        p,
        n,
        c: [r, g, b, if blend { a } else { 255 }],
        val: t.val[k],
        id: t.comp,
        mat: [m, ro],
        flags: u32::from(t.shade),
    }
}

fn draw(
    pass: &mut wgpu::RenderPass<'_>,
    pipe: &wgpu::RenderPipeline,
    buf: &Buf,
    range: std::ops::Range<u32>,
    instanced: bool,
) {
    let Some(b) = &buf.buf else { return };
    if range.is_empty() {
        return;
    }
    pass.set_pipeline(pipe);
    pass.set_vertex_buffer(0, b.slice(..));
    if instanced {
        pass.draw(0..6, range);
    } else {
        pass.draw(range, 0..1);
    }
}

/// A texture copied to a mappable buffer (rows padded to 256 bytes).
struct Readback {
    buf: wgpu::Buffer,
    row: u32,
    w: u32,
    h: u32,
    bpp: u32,
}

impl Readback {
    fn new(rd: &RenderDevice, bpp: u32, w: u32, h: u32) -> Self {
        let row = (w * bpp).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let buf = rd.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("raster readback"),
            size: row as u64 * h as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self { buf, row, w, h, bpp }
    }

    fn copy(&self, enc: &mut wgpu::CommandEncoder, tex: &wgpu::Texture, w: u32, h: u32) {
        enc.copy_texture_to_buffer(
            tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &self.buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.row),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
    }

    /// Starts the mapping (call after the submit, then poll the device).
    fn map(&self) -> std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>> {
        let (tx, rx) = std::sync::mpsc::channel();
        self.buf.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        rx
    }

    /// The tightly packed bytes of the image.
    fn finish(&self, rx: std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>) -> Result<Vec<u8>, String> {
        rx.recv_timeout(Duration::from_secs(2))
            .map_err(|e| format!("map callback timed out: {e}"))?
            .map_err(|e| format!("map_async: {e}"))?;
        let slice = self.buf.slice(..);
        let view = slice.get_mapped_range().map_err(|e| format!("get_mapped_range: {e}"))?;
        let mut out = Vec::with_capacity((self.w * self.h * self.bpp) as usize);
        for y in 0..self.h as usize {
            out.extend_from_slice(&view[y * self.row as usize..y * self.row as usize + (self.w * self.bpp) as usize]);
        }
        drop(view);
        self.buf.unmap();
        Ok(out)
    }
}

// ------------------------------------------------------------------------------------------------ headless entries

/// Renders `scene` once on `rd` (pipelines are built for this call; keep a [`GpuRaster`] for several frames).
pub fn raster_scene(
    rd: &RenderDevice,
    scene: &RenderScene,
    cam: &Cam,
    bg: Color32,
    w: usize,
    h: usize,
    pick: bool,
) -> Result<Raster, String> {
    Ok(GpuRaster::new(rd)?.render(rd, scene, cam, bg, w, h, pick)?.raster)
}

struct Inner {
    rd: Arc<RenderDevice>,
    raster: Mutex<GpuRaster>,
}

/// The `raster` preset on the GPU: a [`StillBackend`] over a process-wide device and [`GpuRaster`].
#[derive(Clone)]
pub struct GpuRasterBackend {
    inner: Arc<Inner>,
}

impl GpuRasterBackend {
    /// A backend on `rd`.
    pub fn new(rd: Arc<RenderDevice>) -> Result<Self, String> {
        let raster = Mutex::new(GpuRaster::new(&rd)?);
        Ok(Self { inner: Arc::new(Inner { rd, raster }) })
    }

    /// The process-wide backend (shared device, pipelines built once). A failed creation is not remembered, and a
    /// backend whose device was lost is replaced by a new one.
    pub fn shared() -> Result<Self, String> {
        static SHARED: Mutex<Option<GpuRasterBackend>> = Mutex::new(None);
        let mut slot = SHARED.lock().unwrap_or_else(|p| {
            SHARED.clear_poison();
            let mut g = p.into_inner();
            *g = None;
            g
        });
        if let Some(b) = slot.as_ref()
            && b.inner.rd.lost().is_none()
        {
            return Ok(b.clone());
        }
        let rd = super::device::shared_device().map_err(|e| e.to_string())?;
        let b = Self::new(rd)?;
        *slot = Some(b.clone());
        Ok(b)
    }

    pub fn device(&self) -> &Arc<RenderDevice> {
        &self.inner.rd
    }
}

impl StillBackend for GpuRasterBackend {
    fn name(&self) -> &'static str {
        "gpu_raster"
    }

    fn adapter(&self) -> Option<String> {
        Some(self.inner.rd.caps.summary_line())
    }

    fn render_with(
        &self,
        scene: &RenderScene,
        cam: &Cam,
        bg: Color32,
        req: &StillRequest,
        want: &super::export::StillOutputs,
    ) -> Result<BackendImage, String> {
        let out = self.inner.raster.lock().map_err(|_| "the GPU raster is poisoned".to_string())?.render(
            &self.inner.rd,
            scene,
            cam,
            bg,
            req.width,
            req.height,
            false,
        )?;
        let info = serde_json::json!({
            "samples": out.samples,
            "prepare_ms": out.prepare_ms,
            "gpu_ms": out.gpu_ms,
            "readback_ms": out.readback_ms,
            "triangles": out.triangles,
            "spheres": out.spheres,
            "segments": out.segments,
        });
        let rgba = out.raster.rgba_bytes();
        let extra = super::export::StillExtra {
            linear: want.linear.then(|| super::export::decode_rgba8(&rgba)),
            scene_referred: false,
            ..Default::default()
        };
        Ok(BackendImage {
            rgba,
            project_ms: out.prepare_ms,
            raster_ms: out.gpu_ms + out.readback_ms,
            spp: 1,
            info: Some(info),
            extra,
        })
    }
}

/// The backend of the `raster` preset: the GPU raster when a device with compute shaders exists, `OMP_SOFTWARE_3D` is unset and
/// `OMP_RASTER=cpu` is not given, else the software rasterizer. The second value says why.
pub fn raster_backend() -> (Box<dyn StillBackend>, String) {
    if std::env::var_os("OMP_SOFTWARE_3D").is_some()
        || std::env::var("OMP_RASTER").is_ok_and(|v| v.trim().eq_ignore_ascii_case("cpu"))
    {
        return (Box::new(CpuRaster), "software rasterizer requested (OMP_SOFTWARE_3D or OMP_RASTER=cpu)".to_string());
    }
    match GpuRasterBackend::shared() {
        Ok(b) => (Box::new(b), "GPU raster".to_string()),
        Err(e) => (Box::new(CpuRaster), format!("software rasterizer (no GPU raster: {e})")),
    }
}
