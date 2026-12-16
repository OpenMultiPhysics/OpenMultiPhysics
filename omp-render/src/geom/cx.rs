//! CX geometry path: compute passes deform the vertices and cull meshlets into vertex / index buffers plus indirect
//! draw arguments, then `draw_indexed_indirect`. Works on any adapter with compute shaders and indirect execution.
//!
//! [`TriDraw`] is the render half of the path: it draws any buffer of 32-byte vertices (position + scalar, normal + packed
//! color) and is shared with the other CX stages (isosurface, tubes, glyphs, particles).

use super::{COMMON_WGSL, DRAW_WGSL, FRAG_WGSL, FrameUniforms, GeoGpu, source};
use crate::device::RenderDevice;
use crate::util::{buffer_empty, read_buffer, with_error_scopes};
use std::borrow::Cow;

const CX_WGSL: &str = include_str!("../shaders/geom_cx.wgsl");

/// Vertex written by `cx_deform` and by the triangle stages (32 bytes).
pub const VERTEX_STRIDE: u64 = 32;

fn cx_module(rd: &RenderDevice) -> wgpu::ShaderModule {
    let src = source(&[DRAW_WGSL, COMMON_WGSL, CX_WGSL, FRAG_WGSL]);
    rd.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("geom_cx"),
        source: wgpu::ShaderSource::Wgsl(Cow::Owned(src)),
    })
}

/// Begins a render pass into `color` (resolved to `resolve` when it is multisampled) and `depth` (standard depth, cleared
/// to 1).
pub fn begin_draw_pass<'e>(
    enc: &'e mut wgpu::CommandEncoder,
    label: &str,
    color: &wgpu::TextureView,
    resolve: Option<&wgpu::TextureView>,
    depth: &wgpu::TextureView,
    clear: wgpu::Color,
) -> wgpu::RenderPass<'e> {
    enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: color,
            depth_slice: None,
            resolve_target: resolve,
            ops: wgpu::Operations { load: wgpu::LoadOp::Clear(clear), store: wgpu::StoreOp::Store },
        })],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: depth,
            depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Discard }),
            stencil_ops: None,
        }),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    })
}

/// The render pipeline of the CX paths: `vs_cx` projects the vertices of a vertex buffer with the matrix of the frame
/// uniforms, `fs_main` shades them.
pub struct TriDraw {
    pub pipeline: wgpu::RenderPipeline,
    pub bind: wgpu::BindGroup,
}

impl TriDraw {
    /// A draw pipeline for the target formats (`samples` of the color and depth targets).
    pub fn new(
        rd: &RenderDevice,
        frame: &FrameUniforms,
        color: wgpu::TextureFormat,
        depth: wgpu::TextureFormat,
        samples: u32,
    ) -> Result<Self, String> {
        with_error_scopes(rd, || Self::from_module(rd, frame, &cx_module(rd), color, depth, samples))
            .map_err(|e| format!("geom_cx.wgsl: {e}"))
    }

    fn from_module(
        rd: &RenderDevice,
        frame: &FrameUniforms,
        module: &wgpu::ShaderModule,
        color: wgpu::TextureFormat,
        depth: wgpu::TextureFormat,
        samples: u32,
    ) -> Self {
        // The draw reads the vertex, index and argument buffers that the compute passes write, so the draw pass binds only
        // the parameters and the colormap (a buffer cannot be a storage binding and a vertex buffer in one usage scope).
        let bgl = rd.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cx draw bgl"),
            entries: &FrameUniforms::draw_layout_entries(),
        });
        let layout = rd.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cx draw layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let bind = rd.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cx draw bind"),
            layout: &bgl,
            entries: &frame.draw_bind_entries(),
        });
        let attrs = [
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 0, shader_location: 0 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 16, shader_location: 1 },
        ];
        let pipeline = rd.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("cx render"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module,
                entry_point: Some("vs_cx"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: VERTEX_STRIDE,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &attrs,
                })],
            },
            primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState { count: samples.max(1), ..Default::default() },
            fragment: Some(wgpu::FragmentState {
                module,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        Self { pipeline, bind }
    }

    /// Draws `verts` with the arguments at the start of `args` (`DrawIndirectArgs`: vertex count, instance count, first
    /// vertex, first instance).
    pub fn draw_indirect(&self, pass: &mut wgpu::RenderPass<'_>, verts: &wgpu::Buffer, args: &wgpu::Buffer) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind, &[]);
        pass.set_vertex_buffer(0, verts.slice(..));
        pass.draw_indirect(args, 0);
    }

    /// Draws `verts` with `count` vertices (a count known on the host).
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, verts: &wgpu::Buffer, count: u32) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind, &[]);
        pass.set_vertex_buffer(0, verts.slice(..));
        pass.draw(0..count, 0..1);
    }
}

pub struct Cx {
    deform: wgpu::ComputePipeline,
    scan: wgpu::ComputePipeline,
    cull: wgpu::ComputePipeline,
    draw: TriDraw,
    bind: wgpu::BindGroup,
    out_verts: wgpu::Buffer,
    out_idx: wgpu::Buffer,
    args: wgpu::Buffer,
    n_meshlets: u32,
    n_vertices: u32,
}

impl Cx {
    pub fn new(
        rd: &RenderDevice,
        geo: &GeoGpu,
        n_triangles: u32,
        color: wgpu::TextureFormat,
        depth: wgpu::TextureFormat,
    ) -> Result<Self, String> {
        Self::new_msaa(rd, geo, n_triangles, color, depth, 1)
    }

    /// As [`new`](Self::new) for multisampled targets.
    pub fn new_msaa(
        rd: &RenderDevice,
        geo: &GeoGpu,
        n_triangles: u32,
        color: wgpu::TextureFormat,
        depth: wgpu::TextureFormat,
        samples: u32,
    ) -> Result<Self, String> {
        let mut entries = GeoGpu::common_layout_entries(wgpu::ShaderStages::COMPUTE);
        for b in 7..10u32 {
            entries.push(wgpu::BindGroupLayoutEntry {
                binding: b,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            });
        }
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: 11,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        });
        let bgl = rd
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("cx bgl"), entries: &entries });
        let layout = rd.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cx layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let out_verts = buffer_empty(
            rd,
            "cx vertices",
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_SRC,
            geo.n_vertices as u64 * VERTEX_STRIDE,
        );
        let out_idx = buffer_empty(
            rd,
            "cx indices",
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDEX,
            n_triangles as u64 * 12,
        );
        let args = buffer_empty(
            rd,
            "cx args",
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            32,
        );
        let offs =
            buffer_empty(rd, "cx meshlet offsets", wgpu::BufferUsages::STORAGE, geo.n_meshlets.max(1) as u64 * 4);
        let mut bind_entries = geo.common_bind_entries();
        bind_entries.push(wgpu::BindGroupEntry { binding: 11, resource: offs.as_entire_binding() });
        bind_entries.push(wgpu::BindGroupEntry { binding: 7, resource: out_verts.as_entire_binding() });
        bind_entries.push(wgpu::BindGroupEntry { binding: 8, resource: out_idx.as_entire_binding() });
        bind_entries.push(wgpu::BindGroupEntry { binding: 9, resource: args.as_entire_binding() });
        let bind = rd.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cx bind"),
            layout: &bgl,
            entries: &bind_entries,
        });
        let frame = geo.frame();
        let (deform, scan, cull, draw) = with_error_scopes(rd, || {
            let module = cx_module(rd);
            let cp = |name: &str| {
                rd.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(name),
                    layout: Some(&layout),
                    module: &module,
                    entry_point: Some(name),
                    compilation_options: Default::default(),
                    cache: None,
                })
            };
            (
                cp("cx_deform"),
                cp("cx_scan"),
                cp("cx_cull"),
                TriDraw::from_module(rd, &frame, &module, color, depth, samples),
            )
        })
        .map_err(|e| format!("geom_cx.wgsl: {e}"))?;
        Ok(Self {
            deform,
            scan,
            cull,
            draw,
            bind,
            out_verts,
            out_idx,
            args,
            n_meshlets: geo.n_meshlets,
            n_vertices: geo.n_vertices,
        })
    }

    /// Records the deformation pass only (the vertices of the whole mesh, no culling).
    pub fn record_deform(&self, enc: &mut wgpu::CommandEncoder) {
        let mut p =
            enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("cx deform"), timestamp_writes: None });
        p.set_pipeline(&self.deform);
        p.set_bind_group(0, &self.bind, &[]);
        p.dispatch_workgroups(self.n_vertices.div_ceil(64), 1, 1);
    }

    /// Records the compute passes (deform, scan of the visible meshlets, cull) of one frame.
    pub fn record_compute(&self, rd: &RenderDevice, enc: &mut wgpu::CommandEncoder) {
        rd.queue.write_buffer(&self.args, 0, bytemuck::cast_slice(&[0u32, 1, 0, 0, 0, 0, 0, 0]));
        self.record_deform(enc);
        {
            let mut p =
                enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("cx scan"), timestamp_writes: None });
            p.set_pipeline(&self.scan);
            p.set_bind_group(0, &self.bind, &[]);
            p.dispatch_workgroups(1, 1, 1);
        }
        let mut p =
            enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("cx cull"), timestamp_writes: None });
        p.set_pipeline(&self.cull);
        p.set_bind_group(0, &self.bind, &[]);
        p.dispatch_workgroups(self.n_meshlets, 1, 1);
    }

    /// Records one frame: the two compute passes, then the render pass into `color` / `depth`.
    pub fn record(
        &self,
        rd: &RenderDevice,
        enc: &mut wgpu::CommandEncoder,
        color: &wgpu::TextureView,
        depth: &wgpu::TextureView,
        clear: wgpu::Color,
    ) {
        self.record_resolve(rd, enc, color, None, depth, clear);
    }

    /// As [`record`](Self::record) for a multisampled `color` resolved into `resolve`.
    pub fn record_resolve(
        &self,
        rd: &RenderDevice,
        enc: &mut wgpu::CommandEncoder,
        color: &wgpu::TextureView,
        resolve: Option<&wgpu::TextureView>,
        depth: &wgpu::TextureView,
        clear: wgpu::Color,
    ) {
        self.record_compute(rd, enc);
        let mut p = begin_draw_pass(enc, "cx draw", color, resolve, depth, clear);
        p.set_pipeline(&self.draw.pipeline);
        p.set_bind_group(0, &self.draw.bind, &[]);
        p.set_vertex_buffer(0, self.out_verts.slice(..));
        p.set_index_buffer(self.out_idx.slice(..), wgpu::IndexFormat::Uint32);
        p.draw_indexed_indirect(&self.args, 0);
    }

    /// Index count and visible meshlet count of the last frame.
    pub fn read_counts(&self, rd: &RenderDevice) -> Result<(u32, u32), String> {
        let raw = read_buffer(rd, &self.args, 32)?;
        let w: &[u32] = bytemuck::cast_slice(&raw);
        Ok((w[0], w[5]))
    }

    /// Deforms the whole mesh with the current parameters (no culling) and returns the vertices: position (xyz) and the raw
    /// scalar (w). The path tracer's BVH and the readback of the deformed shape take their input from here.
    pub fn read_deformed(&self, rd: &RenderDevice) -> Result<Vec<[f32; 4]>, String> {
        let mut enc =
            rd.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("cx deform readback") });
        self.record_deform(&mut enc);
        rd.queue.submit([enc.finish()]);
        let raw = read_buffer(rd, &self.out_verts, self.n_vertices as u64 * VERTEX_STRIDE)?;
        let words: Vec<f32> = bytemuck::pod_collect_to_vec(&raw);
        // 8 floats per vertex: position + scalar, normal + color
        Ok(words.chunks_exact(8).map(|v| [v[0], v[1], v[2], v[3]]).collect())
    }
}
