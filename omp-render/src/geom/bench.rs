//! Geometry spike: frame time of the three geometry paths (CPU vertex upload, CX compute + indirect draw,
//! MS mesh shaders) on one mesh, with the images compared against the CPU path.
//!
//! The CPU path mirrors what the 3D viewer does per frame: deform the vertices, project them on the CPU, upload the
//! clip-space vertex buffer and draw with a static index buffer. CX and MS keep the mesh on the device and only
//! write a 256-byte parameter block per frame.

use super::cx::{Cx, begin_draw_pass};
use super::meshlet::MeshletParams;
use super::ms::Ms;
use super::{
    CULL_CONE, CULL_FRUSTUM, Camera, DRAW_WGSL, FRAG_WGSL, FrameUniforms, GeoGpu, GeoMesh, Mat4, source, transform,
};
use crate::device::RenderDevice;
use crate::spike::SpikeScene;
use crate::util::{buffer_empty, buffer_with, with_error_scopes};
use bytemuck::{Pod, Zeroable};
use serde::Serialize;
use std::borrow::Cow;
use std::time::Instant;

const CPU_WGSL: &str = include_str!("../shaders/geom_cpu.wgsl");
pub const COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
pub const CLEAR: wgpu::Color = wgpu::Color { r: 0.10, g: 0.11, b: 0.13, a: 1.0 };

#[derive(Clone, Debug)]
pub struct GeoBenchOptions {
    pub width: u32,
    pub height: u32,
    /// Frames of the latency measurement (submit + wait per frame) of every path.
    pub frames: u32,
    /// Frames in flight of the throughput measurement.
    pub in_flight: u32,
    /// Largest synthetic displacement [render-space units, scene radius 1].
    pub amplitude: f32,
    /// The camera (None: the orbit camera of the spike scenes, render space with scene radius 1).
    pub camera: Option<Camera>,
}

impl Default for GeoBenchOptions {
    fn default() -> Self {
        Self { width: 1920, height: 1080, frames: 60, in_flight: 8, amplitude: 0.04, camera: None }
    }
}

#[derive(Clone, Debug, Serialize, Default)]
pub struct PathReport {
    pub path: String,
    pub available: bool,
    /// Why the path is missing or failed.
    pub error: Option<String>,
    pub setup_ms: f64,
    /// Median wall time of encode + submit + wait for one frame (includes the CPU work of the path).
    pub frame_ms_median: f64,
    pub frame_ms_p90: f64,
    /// Median wall time per frame with several frames in flight.
    pub pipelined_ms_median: f64,
    pub visible_meshlets: Option<u32>,
    pub visible_triangles: Option<u32>,
    /// Largest channel difference (0..255) to the CPU path image, and pixels differing by more than 2.
    pub max_channel_diff: Option<u32>,
    pub pixels_over_2: Option<u32>,
}

#[derive(Clone, Debug, Serialize)]
pub struct GeoReport {
    pub adapter: String,
    pub width: u32,
    pub height: u32,
    pub vertices: u32,
    pub triangles: u32,
    pub meshlets: u32,
    pub meshlet_max_vertices: u32,
    pub meshlet_max_triangles: u32,
    pub mean_meshlet_fill_vertices: f64,
    pub mean_meshlet_fill_triangles: f64,
    pub meshlet_build_ms: f64,
    pub paths: Vec<PathReport>,
    /// Result of the MSL passthrough mesh probe (centre pixel) or why it failed.
    pub msl_passthrough: Option<String>,
    pub device_errors: Vec<String>,
}

/// A single-sample color and depth target of the benchmark and the geometry check.
pub struct Target {
    color: wgpu::Texture,
    pub color_view: wgpu::TextureView,
    pub depth_view: wgpu::TextureView,
}

impl Target {
    pub fn new(rd: &RenderDevice, w: u32, h: u32) -> Self {
        let size = wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 };
        let color = rd.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("geom color"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: COLOR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let depth = rd.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("geom depth"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let color_view = color.create_view(&Default::default());
        let depth_view = depth.create_view(&Default::default());
        Self { color, color_view, depth_view }
    }

    /// The color image as tightly packed RGBA8.
    pub fn read(&self, rd: &RenderDevice, w: u32, h: u32) -> Result<Vec<u8>, String> {
        let row = (w * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let staging = buffer_empty(
            rd,
            "geom readback",
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            row as u64 * h as u64,
        );
        let mut enc = rd.device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            self.color.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(h) },
            },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        rd.queue.submit([enc.finish()]);
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        rd.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| format!("poll: {e}"))?;
        rx.recv().map_err(|e| e.to_string())?.map_err(|e| e.to_string())?;
        let view = slice.get_mapped_range().map_err(|e| e.to_string())?;
        let mut out = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h as usize {
            out.extend_from_slice(&view[y * row as usize..y * row as usize + (w * 4) as usize]);
        }
        drop(view);
        staging.unmap();
        Ok(out)
    }
}

/// Vertex of the CPU path: clip-space position, normal and normalized scalar, vertex color (alpha 0: use the colormap).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct CpuVert {
    clip: [f32; 4],
    ns: [f32; 4],
    col: [u8; 4],
}

/// The CPU path: per-frame deformation and projection on the CPU, vertex buffer upload, indexed draw.
struct CpuPath {
    pipeline: wgpu::RenderPipeline,
    bind: wgpu::BindGroup,
    verts: wgpu::Buffer,
    indices: wgpu::Buffer,
    index_count: u32,
    scratch: Vec<CpuVert>,
}

impl CpuPath {
    fn new(rd: &RenderDevice, g: &GeoMesh, frame: &FrameUniforms) -> Result<Self, String> {
        let src = source(&[DRAW_WGSL, CPU_WGSL, FRAG_WGSL]);
        let bgl = rd.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cpu bgl"),
            entries: &FrameUniforms::draw_layout_entries(),
        });
        let layout = rd.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cpu layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let bind = rd.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cpu bind"),
            layout: &bgl,
            entries: &frame.draw_bind_entries(),
        });
        let attrs = [
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 0, shader_location: 0 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 16, shader_location: 1 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Unorm8x4, offset: 32, shader_location: 2 },
        ];
        let pipeline = with_error_scopes(rd, || {
            let module = rd.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("geom_cpu"),
                source: wgpu::ShaderSource::Wgsl(Cow::Owned(src)),
            });
            rd.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("cpu render"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_cpu"),
                    compilation_options: Default::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<CpuVert>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &attrs,
                    })],
                },
                primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Less),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: COLOR_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        })
        .map_err(|e| format!("geom_cpu.wgsl: {e}"))?;
        let flat: Vec<u32> = g.triangles.iter().flatten().copied().collect();
        Ok(Self {
            pipeline,
            bind,
            verts: buffer_empty(
                rd,
                "cpu vertices",
                wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                g.rest.len() as u64 * std::mem::size_of::<CpuVert>() as u64,
            ),
            indices: buffer_with(rd, "cpu indices", wgpu::BufferUsages::INDEX, bytemuck::cast_slice(&flat)),
            index_count: flat.len() as u32,
            scratch: vec![CpuVert::default(); g.rest.len()],
        })
    }

    fn record(
        &mut self,
        rd: &RenderDevice,
        enc: &mut wgpu::CommandEncoder,
        t: &Target,
        g: &GeoMesh,
        mvp: &Mat4,
        scale: f32,
    ) {
        let (lo, inv) = (g.scalar_range.0, 1.0 / (g.scalar_range.1 - g.scalar_range.0).max(1e-30));
        for (i, o) in self.scratch.iter_mut().enumerate() {
            let (r, d) = (g.rest[i], g.disp[i]);
            let c = transform(mvp, [r[0] + scale * d[0], r[1] + scale * d[1], r[2] + scale * d[2], 1.0]);
            let n = g.normals[i];
            *o = CpuVert { clip: c, ns: [n[0], n[1], n[2], (r[3] - lo) * inv], col: unpack_color(n[3]) };
        }
        rd.queue.write_buffer(&self.verts, 0, bytemuck::cast_slice(&self.scratch));
        let mut p = begin_draw_pass(enc, "cpu draw", &t.color_view, None, &t.depth_view, CLEAR);
        p.set_pipeline(&self.pipeline);
        p.set_bind_group(0, &self.bind, &[]);
        p.set_vertex_buffer(0, self.verts.slice(..));
        p.set_index_buffer(self.indices.slice(..), wgpu::IndexFormat::Uint32);
        p.draw_indexed(0..self.index_count, 0, 0..1);
    }
}

pub fn median(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn percentile(v: &mut [f64], q: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() - 1) as f64 * q).round() as usize]
}

/// Times `frame(k)` (records and submits one frame): latency per frame, then frames in flight.
pub fn time_path(rd: &RenderDevice, opts: &GeoBenchOptions, mut frame: impl FnMut(u32)) -> (f64, f64, f64) {
    for k in 0..4 {
        frame(k);
    }
    rd.wait();
    let mut lat = Vec::new();
    for k in 0..opts.frames {
        let t0 = Instant::now();
        frame(k);
        rd.wait();
        lat.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    let mut pip = Vec::new();
    for rep in 0..6 {
        let t0 = Instant::now();
        for k in 0..opts.in_flight {
            frame(rep * opts.in_flight + k);
        }
        rd.wait();
        pip.push(t0.elapsed().as_secs_f64() * 1e3 / opts.in_flight as f64);
    }
    (median(&mut lat.clone()), percentile(&mut lat, 0.9), median(&mut pip))
}

pub fn anim(k: u32) -> f32 {
    0.5 + 0.5 * (k as f32 * 0.21).sin()
}

/// Largest channel difference (0..255) of two RGBA images and the number of pixels that differ by more than 2.
pub fn compare(a: &[u8], b: &[u8]) -> (u32, u32) {
    let mut max = 0u32;
    let mut over = 0u32;
    for (p, q) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
        let d = (0..3).map(|c| (p[c] as i32 - q[c] as i32).unsigned_abs()).max().unwrap_or(0);
        max = max.max(d);
        if d > 2 {
            over += 1;
        }
    }
    (max, over)
}

/// The color of a vertex from the `w` of its normal (the shaders' `unpack_vcolor`): alpha 0 means "use the colormap".
pub fn unpack_color(w: f32) -> [u8; 4] {
    let b = w.to_bits();
    if b >> 24 != 0x3F {
        return [0; 4];
    }
    [(b & 255) as u8, ((b >> 8) & 255) as u8, ((b >> 16) & 255) as u8, 255]
}

/// Runs the three paths on the scene. Returns the report and the images (`cpu`, `cx`, `ms`, `cx_cone`, `ms_cone`).
pub fn run_geom_bench(
    rd: &RenderDevice,
    scene: &SpikeScene,
    opts: &GeoBenchOptions,
) -> Result<(GeoReport, Vec<(String, Vec<u8>)>), String> {
    let lim = &rd.caps.mesh_limits;
    let params = if rd.request.mesh_shaders {
        MeshletParams::for_limits(lim.max_mesh_output_vertices, lim.max_mesh_output_primitives)
    } else {
        MeshletParams::default()
    };
    let t0 = Instant::now();
    let g = GeoMesh::from_scene(scene, params, opts.amplitude);
    let meshlet_build_ms = t0.elapsed().as_secs_f64() * 1e3;
    run_geom_bench_mesh(rd, &g, params, meshlet_build_ms, opts)
}

/// The three paths on a prepared mesh (`params` and `meshlet_build_ms` are for the report).
pub fn run_geom_bench_mesh(
    rd: &RenderDevice,
    g: &GeoMesh,
    params: MeshletParams,
    meshlet_build_ms: f64,
    opts: &GeoBenchOptions,
) -> Result<(GeoReport, Vec<(String, Vec<u8>)>), String> {
    let (w, h) = (opts.width, opts.height);
    if g.meshlets.meshlets.is_empty() {
        return Err("the scene has no triangles".into());
    }
    let cam = opts.camera.unwrap_or_else(|| Camera::orbit(w as f32 / h as f32));
    let geo = GeoGpu::upload(rd, g);
    let target = Target::new(rd, w, h);
    let n_ml = g.meshlets.meshlets.len() as f64;
    let mut report = GeoReport {
        adapter: rd.caps.summary_line(),
        width: w,
        height: h,
        vertices: g.rest.len() as u32,
        triangles: g.triangles.len() as u32,
        meshlets: n_ml as u32,
        meshlet_max_vertices: params.max_vertices,
        meshlet_max_triangles: params.max_triangles,
        mean_meshlet_fill_vertices: g.meshlets.meshlets.iter().map(|m| m.vertex_count as f64).sum::<f64>() / n_ml,
        mean_meshlet_fill_triangles: g.meshlets.meshlets.iter().map(|m| m.triangle_count as f64).sum::<f64>() / n_ml,
        meshlet_build_ms,
        paths: Vec::new(),
        msl_passthrough: None,
        device_errors: Vec::new(),
    };
    let mut images: Vec<(String, Vec<u8>)> = Vec::new();
    let set_params = |scale: f32, flags: u32| geo.write_params(rd, &g.params(&cam, scale, flags));

    // ---- CPU (the fragment stage reads the light from the shared uniform: write it first)
    let mut cpu_img = Vec::new();
    set_params(1.0, CULL_FRUSTUM);
    {
        let mut r = PathReport { path: "cpu".into(), ..Default::default() };
        let t = Instant::now();
        match CpuPath::new(rd, g, &geo.frame()) {
            Ok(mut path) => {
                r.available = true;
                r.setup_ms = t.elapsed().as_secs_f64() * 1e3;
                let mut frame = |k: u32| {
                    let mut enc = rd.device.create_command_encoder(&Default::default());
                    path.record(rd, &mut enc, &target, g, &cam.view_proj, anim(k));
                    rd.queue.submit([enc.finish()]);
                };
                let (m, p90, pip) = time_path(rd, opts, &mut frame);
                (r.frame_ms_median, r.frame_ms_p90, r.pipelined_ms_median) = (m, p90, pip);
                let mut enc = rd.device.create_command_encoder(&Default::default());
                path.record(rd, &mut enc, &target, g, &cam.view_proj, 1.0);
                rd.queue.submit([enc.finish()]);
                cpu_img = target.read(rd, w, h)?;
                images.push(("cpu".into(), cpu_img.clone()));
            }
            Err(e) => r.error = Some(e),
        }
        report.paths.push(r);
    }

    // ---- CX (frustum culling; the normal cone variant afterwards)
    match Cx::new(rd, &geo, g.triangles.len() as u32, COLOR_FORMAT, DEPTH_FORMAT) {
        Ok(cx) => {
            for (name, flags) in [("cx", CULL_FRUSTUM), ("cx_cone", CULL_FRUSTUM | CULL_CONE)] {
                let mut r = PathReport { path: name.into(), available: true, ..Default::default() };
                let mut frame = |k: u32| {
                    set_params(anim(k), flags);
                    let mut enc = rd.device.create_command_encoder(&Default::default());
                    cx.record(rd, &mut enc, &target.color_view, &target.depth_view, CLEAR);
                    rd.queue.submit([enc.finish()]);
                };
                let (m, p90, pip) = time_path(rd, opts, &mut frame);
                (r.frame_ms_median, r.frame_ms_p90, r.pipelined_ms_median) = (m, p90, pip);
                set_params(1.0, flags);
                let mut enc = rd.device.create_command_encoder(&Default::default());
                cx.record(rd, &mut enc, &target.color_view, &target.depth_view, CLEAR);
                rd.queue.submit([enc.finish()]);
                let img = target.read(rd, w, h)?;
                if let Ok((idx, vis)) = cx.read_counts(rd) {
                    r.visible_meshlets = Some(vis);
                    r.visible_triangles = Some(idx / 3);
                }
                if !cpu_img.is_empty() {
                    let (mx, over) = compare(&cpu_img, &img);
                    (r.max_channel_diff, r.pixels_over_2) = (Some(mx), Some(over));
                }
                images.push((name.into(), img));
                report.paths.push(r);
            }
        }
        Err(e) => report.paths.push(PathReport { path: "cx".into(), error: Some(e), ..Default::default() }),
    }

    // ---- MS
    if !rd.request.mesh_shaders || std::env::var_os("OMP_G3M_NO_MS").is_some() {
        report.paths.push(PathReport {
            path: "ms".into(),
            error: Some(format!(
                "not available on this device (geometry path {:?}, see render-caps)",
                rd.caps.hardware_geometry_path
            )),
            ..Default::default()
        });
    } else {
        let t = Instant::now();
        match Ms::new(rd, &geo, COLOR_FORMAT, DEPTH_FORMAT) {
            Ok(ms) => {
                let setup = t.elapsed().as_secs_f64() * 1e3;
                for (name, flags) in [("ms", CULL_FRUSTUM), ("ms_cone", CULL_FRUSTUM | CULL_CONE)] {
                    let mut r =
                        PathReport { path: name.into(), available: true, setup_ms: setup, ..Default::default() };
                    let mut frame = |k: u32| {
                        set_params(anim(k), flags);
                        let mut enc = rd.device.create_command_encoder(&Default::default());
                        ms.record(rd, &mut enc, &target.color_view, &target.depth_view, CLEAR);
                        rd.queue.submit([enc.finish()]);
                    };
                    let (m, p90, pip) = time_path(rd, opts, &mut frame);
                    (r.frame_ms_median, r.frame_ms_p90, r.pipelined_ms_median) = (m, p90, pip);
                    set_params(1.0, flags);
                    let mut enc = rd.device.create_command_encoder(&Default::default());
                    ms.record(rd, &mut enc, &target.color_view, &target.depth_view, CLEAR);
                    rd.queue.submit([enc.finish()]);
                    let img = target.read(rd, w, h)?;
                    r.visible_meshlets = ms.read_visible(rd).ok();
                    if !cpu_img.is_empty() {
                        let (mx, over) = compare(&cpu_img, &img);
                        (r.max_channel_diff, r.pixels_over_2) = (Some(mx), Some(over));
                    }
                    images.push((name.into(), img));
                    report.paths.push(r);
                }
            }
            Err(e) => report.paths.push(PathReport { path: "ms".into(), error: Some(e), ..Default::default() }),
        }
    }
    if rd.request.mesh_shaders {
        report.msl_passthrough = Some(match super::ms::passthrough_probe(rd) {
            Ok(px) => format!("ok, centre pixel {px:?}"),
            Err(e) => format!("failed: {e}"),
        });
    }
    report.device_errors = rd.take_errors();
    Ok((report, images))
}
