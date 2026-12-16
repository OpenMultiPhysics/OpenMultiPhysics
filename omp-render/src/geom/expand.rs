//! Expansion of polylines and points into triangles on the GPU: smooth streamline tubes, cone glyphs for vector fields and
//! camera-facing particle quads (impostors). Written once in `geom_expand.wgsl` and wrapped as a compute pass
//! ([`ExpandCx`], triangle buffer that draws and reads back) and as mesh shaders ([`ExpandMs`], straight to the rasterizer).
//!
//! Every item makes a fixed number of triangles, so no counter is needed and the draw has a vertex count the host knows.
//! The particle splats of `MESH_SHADER_POINTS` are not used: the quads work on every device that has either path.

use super::cx::{TriDraw, VERTEX_STRIDE, begin_draw_pass};
use super::ms::{FragGroup, frag_wgsl, mesh_grid, mesh_pipeline};
use super::{DRAW_WGSL, FrameUniforms, pack_color, source};
use crate::device::RenderDevice;
use crate::util::{buffer_empty, buffer_with, read_buffer, with_error_scopes};
use bytemuck::{Pod, Zeroable};
use std::borrow::Cow;

const EXPAND_WGSL: &str = include_str!("../shaders/geom_expand.wgsl");
const EXPAND_CX_WGSL: &str = include_str!("../shaders/geom_expand_cx.wgsl");
const EXPAND_MS_WGSL: &str = include_str!("../shaders/geom_expand_ms.wgsl");

/// What the points expand to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpandKind {
    /// A tube of the radius around the polyline through the points (a NaN point breaks it).
    Tube = 0,
    /// A cone at every point along its vector.
    Glyph = 1,
    /// A quad facing the camera at every point.
    Quad = 2,
}

impl ExpandKind {
    /// Sides of a tube and of a cone (`SIDES` in the shader).
    pub const SIDES: u32 = 8;

    pub fn tris_per_item(self) -> u32 {
        match self {
            ExpandKind::Tube | ExpandKind::Glyph => 2 * Self::SIDES,
            ExpandKind::Quad => 2,
        }
    }

    /// Items of one mesh workgroup.
    pub fn items_per_group(self) -> u32 {
        (20 / self.tris_per_item()).max(1)
    }
}

/// The data of one expansion.
#[derive(Clone, Debug)]
pub struct ExpandInput<'a> {
    pub kind: ExpandKind,
    /// xyz position, w field value (colors through the colormap of the frame uniforms)
    pub points: &'a [[f32; 4]],
    /// glyph directions times magnitudes (xyz); empty for the other kinds
    pub vectors: &'a [[f32; 4]],
    /// tube radius, glyph base radius (0: a quarter of the length) or half width of a particle quad
    pub radius: f32,
    /// glyph length per unit vector
    pub glyph_scale: f32,
    /// camera right and up (particle quads)
    pub right: [f32; 3],
    pub up: [f32; 3],
    /// one color for all items instead of the field colormap
    pub color: Option<[u8; 3]>,
}

impl<'a> ExpandInput<'a> {
    pub fn tubes(points: &'a [[f32; 4]], radius: f32) -> Self {
        Self {
            kind: ExpandKind::Tube,
            points,
            vectors: &[],
            radius,
            glyph_scale: 1.0,
            right: [1.0, 0.0, 0.0],
            up: [0.0, 0.0, 1.0],
            color: None,
        }
    }

    pub fn glyphs(points: &'a [[f32; 4]], vectors: &'a [[f32; 4]], radius: f32, glyph_scale: f32) -> Self {
        Self {
            kind: ExpandKind::Glyph,
            points,
            vectors,
            radius,
            glyph_scale,
            right: [1.0, 0.0, 0.0],
            up: [0.0, 0.0, 1.0],
            color: None,
        }
    }

    pub fn particles(points: &'a [[f32; 4]], radius: f32, right: [f32; 3], up: [f32; 3]) -> Self {
        Self { kind: ExpandKind::Quad, points, vectors: &[], radius, glyph_scale: 1.0, right, up, color: None }
    }

    /// Number of items.
    pub fn items(&self) -> u32 {
        match self.kind {
            ExpandKind::Tube => self.points.len().saturating_sub(1) as u32,
            ExpandKind::Glyph => self.points.len().min(self.vectors.len()) as u32,
            ExpandKind::Quad => self.points.len() as u32,
        }
    }

    pub fn triangles(&self) -> u32 {
        self.items() * self.kind.tris_per_item()
    }
}

/// `ExParams` of `geom_expand.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct ExParams {
    kind: [u32; 4],
    size: [f32; 4],
    right: [f32; 4],
    up: [f32; 4],
}

/// The input of one expansion on the device.
pub struct ExpandGpu {
    kind: ExpandKind,
    items: u32,
    params: wgpu::Buffer,
    points: wgpu::Buffer,
    vectors: wgpu::Buffer,
}

impl ExpandGpu {
    pub fn new(rd: &RenderDevice, input: &ExpandInput) -> Self {
        let st = wgpu::BufferUsages::STORAGE;
        let items = input.items();
        let n = if input.kind == ExpandKind::Tube { input.points.len() } else { items as usize };
        let ex = ExParams {
            kind: [input.kind as u32, items, input.color.map_or(0, |c| pack_color(c).to_bits()), 0],
            size: [input.radius, input.glyph_scale, 0.0, 0.0],
            right: [input.right[0], input.right[1], input.right[2], 0.0],
            up: [input.up[0], input.up[1], input.up[2], 0.0],
        };
        Self {
            kind: input.kind,
            items,
            params: buffer_with(rd, "expand params", wgpu::BufferUsages::UNIFORM, bytemuck::bytes_of(&ex)),
            points: buffer_with(
                rd,
                "expand points",
                st,
                bytemuck::cast_slice(&input.points[..n.min(input.points.len())]),
            ),
            vectors: buffer_with(
                rd,
                "expand vectors",
                st,
                bytemuck::cast_slice(&input.vectors[..(items as usize).min(input.vectors.len())]),
            ),
        }
    }

    pub fn kind(&self) -> ExpandKind {
        self.kind
    }

    pub fn items(&self) -> u32 {
        self.items
    }

    pub fn triangles(&self) -> u32 {
        self.items * self.kind.tris_per_item()
    }
}

fn ro_storage(binding: u32, vis: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: vis,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn input_layout_entries(vis: wgpu::ShaderStages) -> Vec<wgpu::BindGroupLayoutEntry> {
    vec![
        wgpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: vis,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        },
        ro_storage(2, vis),
        ro_storage(3, vis),
    ]
}

fn input_bind_entries(g: &ExpandGpu) -> Vec<wgpu::BindGroupEntry<'_>> {
    vec![
        wgpu::BindGroupEntry { binding: 1, resource: g.params.as_entire_binding() },
        wgpu::BindGroupEntry { binding: 2, resource: g.points.as_entire_binding() },
        wgpu::BindGroupEntry { binding: 3, resource: g.vectors.as_entire_binding() },
    ]
}

// ------------------------------------------------------------------------------------------------ CX

/// The compute wrapper. The triangle buffer grows with the largest input seen.
pub struct ExpandCx {
    pipeline: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
    tris: Option<wgpu::Buffer>,
    capacity: u32,
    /// triangles of the last expansion
    count: u32,
}

impl ExpandCx {
    pub fn new(rd: &RenderDevice) -> Result<Self, String> {
        let vis = wgpu::ShaderStages::COMPUTE;
        let mut entries = input_layout_entries(vis);
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: 8,
            visibility: vis,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        });
        let bgl = rd.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("expand cx bgl"),
            entries: &entries,
        });
        let layout = rd.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("expand cx layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let src = source(&[DRAW_WGSL, EXPAND_WGSL, EXPAND_CX_WGSL]);
        let pipeline = with_error_scopes(rd, || {
            let module = rd.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("geom_expand_cx"),
                source: wgpu::ShaderSource::Wgsl(Cow::Owned(src)),
            });
            rd.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("ex_cx_main"),
                layout: Some(&layout),
                module: &module,
                entry_point: Some("ex_cx_main"),
                compilation_options: Default::default(),
                cache: None,
            })
        })
        .map_err(|e| format!("geom_expand_cx.wgsl: {e}"))?;
        Ok(Self { pipeline, bgl, tris: None, capacity: 0, count: 0 })
    }

    /// Records the expansion of `input` into the triangle buffer.
    pub fn record(
        &mut self,
        rd: &RenderDevice,
        enc: &mut wgpu::CommandEncoder,
        input: &ExpandGpu,
    ) -> Result<(), String> {
        let total = input.triangles();
        if total > self.capacity {
            let cap = total.max(self.capacity.saturating_mul(2)).max(256);
            let bytes = cap as u64 * 3 * VERTEX_STRIDE;
            if bytes > rd.device.limits().max_storage_buffer_binding_size as u64
                || bytes > rd.device.limits().max_buffer_size
            {
                return Err(format!("{total} triangles need more than the device's buffer limits allow"));
            }
            self.tris = Some(buffer_empty(
                rd,
                "expand triangles",
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_SRC,
                bytes,
            ));
            self.capacity = cap;
        }
        self.count = total;
        let Some(tris) = &self.tris else { return Ok(()) };
        if total == 0 {
            return Ok(());
        }
        let mut entries = input_bind_entries(input);
        entries.push(wgpu::BindGroupEntry { binding: 8, resource: tris.as_entire_binding() });
        let bind = rd.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("expand cx bind"),
            layout: &self.bgl,
            entries: &entries,
        });
        let groups = total.div_ceil(64);
        let (gx, gy) = if groups <= 65535 { (groups, 1) } else { (65535, groups.div_ceil(65535)) };
        let mut p =
            enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("expand"), timestamp_writes: None });
        p.set_pipeline(&self.pipeline);
        p.set_bind_group(0, &bind, &[]);
        p.dispatch_workgroups(gx, gy, 1);
        Ok(())
    }

    /// Draws the triangles of the last [`record`](Self::record).
    pub fn draw(&self, draw: &TriDraw, pass: &mut wgpu::RenderPass<'_>) {
        if let (Some(tris), true) = (&self.tris, self.count > 0) {
            draw.draw(pass, tris, self.count * 3);
        }
    }

    /// Expands `input` and returns its triangles (degenerate ones, of invalid items, left out) in the space of the points,
    /// for the BVH of the path tracer.
    pub fn readback_triangles(&mut self, rd: &RenderDevice, input: &ExpandGpu) -> Result<Vec<[[f32; 3]; 3]>, String> {
        let mut enc =
            rd.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("expand readback") });
        self.record(rd, &mut enc, input)?;
        rd.queue.submit([enc.finish()]);
        let (Some(tris), true) = (&self.tris, self.count > 0) else { return Ok(Vec::new()) };
        let raw = read_buffer(rd, tris, self.count as u64 * 3 * VERTEX_STRIDE)?;
        let f: Vec<f32> = bytemuck::pod_collect_to_vec(&raw);
        Ok(f.chunks_exact(24)
            .map(|t| [[t[0], t[1], t[2]], [t[8], t[9], t[10]], [t[16], t[17], t[18]]])
            .filter(|t| {
                t.iter().flatten().all(|c| c.is_finite()) && crate::geom::iso::area(std::slice::from_ref(t)) > 0.0
            })
            .collect())
    }
}

// ------------------------------------------------------------------------------------------------ MS

/// The mesh-shader wrapper.
pub struct ExpandMs {
    pipeline: wgpu::RenderPipeline,
    bgl: wgpu::BindGroupLayout,
    frag: FragGroup,
}

impl ExpandMs {
    pub fn new(
        rd: &RenderDevice,
        color: wgpu::TextureFormat,
        depth: wgpu::TextureFormat,
        samples: u32,
    ) -> Result<Self, String> {
        if !rd.request.mesh_shaders {
            return Err("the device was created without mesh shaders".into());
        }
        let mesh = wgpu::ShaderStages::MESH;
        let mut entries = vec![wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: mesh,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }];
        entries.extend(input_layout_entries(mesh));
        let bgl = rd.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("expand ms bgl"),
            entries: &entries,
        });
        let frag = FragGroup::new(rd);
        let layout = rd.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("expand ms layout"),
            bind_group_layouts: &[Some(&bgl), Some(&frag.layout)],
            immediate_size: 0,
        });
        let src =
            format!("enable wgpu_mesh_shader;\n{}", source(&[DRAW_WGSL, EXPAND_WGSL, EXPAND_MS_WGSL, &frag_wgsl()]));
        let pipeline = mesh_pipeline(rd, "geom_expand_ms", src, &layout, None, "ex_ms", color, depth, samples)?;
        Ok(Self { pipeline, bgl, frag })
    }

    /// Records the render pass of the expansion of `input` into `color` (resolved into `resolve` when multisampled) and `depth`.
    pub fn record(
        &self,
        rd: &RenderDevice,
        enc: &mut wgpu::CommandEncoder,
        frame: &FrameUniforms,
        input: &ExpandGpu,
        color: &wgpu::TextureView,
        resolve: Option<&wgpu::TextureView>,
        depth: &wgpu::TextureView,
        clear: wgpu::Color,
    ) -> Result<(), String> {
        let groups = input.items().div_ceil(input.kind().items_per_group());
        let (gx, gy) = mesh_grid(rd, groups)
            .ok_or_else(|| format!("{groups} mesh workgroups exceed the device's dispatch limits"))?;
        let mut entries = vec![wgpu::BindGroupEntry { binding: 0, resource: frame.params.as_entire_binding() }];
        entries.extend(input_bind_entries(input));
        let bind = rd.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("expand ms bind"),
            layout: &self.bgl,
            entries: &entries,
        });
        let frag_bind = self.frag.bind(rd, frame);
        let mut p = begin_draw_pass(enc, "expand ms draw", color, resolve, depth, clear);
        if groups > 0 {
            p.set_pipeline(&self.pipeline);
            p.set_bind_group(0, &bind, &[]);
            p.set_bind_group(1, &frag_bind, &[]);
            p.draw_mesh_tasks(gx, gy, 1);
        }
        Ok(())
    }
}
