//! GPU isosurface of a [`VolumeGpu`]: marching tetrahedra with the cell decomposition, interpolation, gradient normals and
//! skipping rules of `isosurface` in `app/cfd3d.rs` (same cell-center sampling, a cell with a NaN sample is skipped), so
//! it gives the same triangles. Written once in `mc_common.wgsl` and wrapped as a compute pass ([`IsoCx`], bricks skipped
//! by their [min, max], triangles appended to a buffer that draws and reads back) and as task + mesh shaders ([`IsoMs`],
//! the task stage skips the bricks and lists the cells with a crossing, one mesh workgroup per cell).
//!
//! [`cpu_isosurface`] is the CPU reference on the same [`VolumeGrid`] (the algorithm of `cfd3d.rs` on the grid of the
//! volume contract), [`compare_meshes`] matches two triangle sets.

use super::cx::{TriDraw, VERTEX_STRIDE, begin_draw_pass};
use super::ms::{FragGroup, frag_wgsl, mesh_grid, mesh_pipeline};
use super::{DRAW_WGSL, FrameUniforms, source};
use crate::device::RenderDevice;
use crate::util::{buffer_empty, read_buffer, with_error_scopes};
use crate::volume::{VolumeGpu, VolumeGrid};
use bytemuck::{Pod, Zeroable};
use std::borrow::Cow;
use std::collections::HashMap;

const MC_COMMON_WGSL: &str = include_str!("../shaders/mc_common.wgsl");
const MC_CX_WGSL: &str = include_str!("../shaders/mc_cx.wgsl");
const MC_MS_WGSL: &str = include_str!("../shaders/mc_ms.wgsl");

/// Uniform block of the stage (`McParams` in `mc_common.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct McParams {
    n: [u32; 4],
    nb: [u32; 4],
    origin: [f32; 4],
    h: [f32; 4],
}

/// Where the samples of a volume are in the space of the output: the position of sample (0, 0, 0) and the spacing.
#[derive(Clone, Copy, Debug)]
pub struct IsoSpace {
    pub origin: [f32; 3],
    pub h: [f32; 3],
    /// world position of the origin of the output space
    pub render_origin: [f64; 3],
}

impl IsoSpace {
    /// The space of `g` with the output relative to `render_origin` (world position; `g.lo` keeps f32 coordinates small).
    pub fn of_grid(g: &VolumeGrid, render_origin: [f64; 3]) -> Self {
        Self {
            origin: [0, 1, 2].map(|a| (g.lo[a] + 0.5 * g.h[a] - render_origin[a]) as f32),
            h: g.h.map(|v| v as f32),
            render_origin,
        }
    }

    fn params(&self, n: [u32; 3], nb: [u32; 3], max_tris: u32, level: f32) -> McParams {
        McParams {
            n: [n[0], n[1], n[2], nb[0] * nb[1] * nb[2]],
            nb: [nb[0], nb[1], nb[2], max_tris],
            origin: [self.origin[0], self.origin[1], self.origin[2], 0.0],
            h: [self.h[0], self.h[1], self.h[2], level],
        }
    }
}

/// Triangles of an isosurface: positions and (gradient) normals of the three corners.
#[derive(Clone, Debug, Default)]
pub struct IsoMesh {
    pub positions: Vec<[[f32; 3]; 3]>,
    pub normals: Vec<[[f32; 3]; 3]>,
}

/// What a GPU run did.
#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct IsoStats {
    /// triangles in the buffer
    pub triangles: u32,
    /// triangles the cells produced (more than `triangles` when the capacity was exceeded)
    pub wanted: u32,
    pub overflow: bool,
}

fn volume_layout_entries(vis: wgpu::ShaderStages) -> Vec<wgpu::BindGroupLayoutEntry> {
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
        wgpu::BindGroupLayoutEntry {
            binding: 2,
            visibility: vis,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D3,
                multisampled: false,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 3,
            visibility: vis,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        },
    ]
}

fn rw_storage(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn volume_bind_entries<'a>(params: &'a wgpu::Buffer, vol: &'a VolumeGpu) -> Vec<wgpu::BindGroupEntry<'a>> {
    vec![
        wgpu::BindGroupEntry { binding: 1, resource: params.as_entire_binding() },
        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&vol.view) },
        wgpu::BindGroupEntry { binding: 3, resource: vol.bricks.as_entire_binding() },
    ]
}

fn n_bricks(vol: &VolumeGpu) -> u32 {
    vol.nb[0] * vol.nb[1] * vol.nb[2]
}

// ------------------------------------------------------------------------------------------------ CX

/// The compute wrapper: [`extract`](Self::extract) fills a triangle buffer, [`draw`](Self::draw) draws it,
/// [`readback_triangles`](Self::readback_triangles) hands it to the host (the BVH of the path tracer).
pub struct IsoCx {
    cell: wgpu::ComputePipeline,
    finalize: wgpu::ComputePipeline,
    bind: wgpu::BindGroup,
    params: wgpu::Buffer,
    tris: wgpu::Buffer,
    args: wgpu::Buffer,
    space: IsoSpace,
    n: [u32; 3],
    nb: [u32; 3],
    n_bricks: u32,
    max_tris: u32,
}

impl IsoCx {
    /// `max_tris` is the capacity of the triangle buffer (96 bytes each; the CPU version caps at 400 000).
    pub fn new(rd: &RenderDevice, vol: &VolumeGpu, space: IsoSpace, max_tris: u32) -> Result<Self, String> {
        let max_tris = max_tris.max(1);
        let bytes = max_tris as u64 * 3 * VERTEX_STRIDE;
        if bytes > rd.device.limits().max_storage_buffer_binding_size as u64
            || bytes > rd.device.limits().max_buffer_size
        {
            return Err(format!("{max_tris} triangles need a {bytes} byte buffer, more than the device allows"));
        }
        let vis = wgpu::ShaderStages::COMPUTE;
        let mut entries = volume_layout_entries(vis);
        entries.push(rw_storage(8, vis));
        entries.push(rw_storage(9, vis));
        let bgl = rd.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("iso cx bgl"),
            entries: &entries,
        });
        let layout = rd.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("iso cx layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let params = buffer_empty(
            rd,
            "iso params",
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            std::mem::size_of::<McParams>() as u64,
        );
        let tris = buffer_empty(
            rd,
            "iso triangles",
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_SRC,
            bytes,
        );
        let args = buffer_empty(
            rd,
            "iso args",
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            32,
        );
        let mut bind_entries = volume_bind_entries(&params, vol);
        bind_entries.push(wgpu::BindGroupEntry { binding: 8, resource: tris.as_entire_binding() });
        bind_entries.push(wgpu::BindGroupEntry { binding: 9, resource: args.as_entire_binding() });
        let bind = rd.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("iso cx bind"),
            layout: &bgl,
            entries: &bind_entries,
        });
        let src = source(&[DRAW_WGSL, MC_COMMON_WGSL, MC_CX_WGSL]);
        let (cell, finalize) = with_error_scopes(rd, || {
            let module = rd.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("mc_cx"),
                source: wgpu::ShaderSource::Wgsl(Cow::Owned(src)),
            });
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
            (cp("mc_cx_main"), cp("mc_cx_finalize"))
        })
        .map_err(|e| format!("mc_cx.wgsl: {e}"))?;
        Ok(Self {
            cell,
            finalize,
            bind,
            params,
            tris,
            args,
            space,
            n: vol.n,
            nb: vol.nb,
            n_bricks: n_bricks(vol),
            max_tris,
        })
    }

    /// Records the extraction of the surface at `level` (the compute pass over the bricks and the one that finishes the
    /// draw arguments). The parameters are written to the queue now, so one encoder holds one extraction.
    pub fn extract(&self, rd: &RenderDevice, enc: &mut wgpu::CommandEncoder, level: f32) {
        rd.queue.write_buffer(
            &self.params,
            0,
            bytemuck::bytes_of(&self.space.params(self.n, self.nb, self.max_tris, level)),
        );
        rd.queue.write_buffer(&self.args, 0, bytemuck::cast_slice(&[0u32, 1, 0, 0, 0, 0, 0, 0]));
        let (gx, gy) =
            if self.n_bricks <= 65535 { (self.n_bricks.max(1), 1) } else { (65535, self.n_bricks.div_ceil(65535)) };
        {
            let mut p = enc
                .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("iso cells"), timestamp_writes: None });
            p.set_pipeline(&self.cell);
            p.set_bind_group(0, &self.bind, &[]);
            p.dispatch_workgroups(gx, gy, 1);
        }
        let mut p = enc
            .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("iso finalize"), timestamp_writes: None });
        p.set_pipeline(&self.finalize);
        p.set_bind_group(0, &self.bind, &[]);
        p.dispatch_workgroups(1, 1, 1);
    }

    /// Draws the surface of the last [`extract`](Self::extract) (the encoder of the extraction comes first).
    pub fn draw(&self, draw: &TriDraw, pass: &mut wgpu::RenderPass<'_>) {
        draw.draw_indirect(pass, &self.tris, &self.args);
    }

    /// Triangle counts of the last extraction (blocks until it is done).
    pub fn read_stats(&self, rd: &RenderDevice) -> Result<IsoStats, String> {
        let raw = read_buffer(rd, &self.args, 32)?;
        let w: Vec<u32> = bytemuck::pod_collect_to_vec(&raw);
        Ok(IsoStats { triangles: w[0] / 3, wanted: w[4], overflow: w[4] > w[0] / 3 })
    }

    /// Runs the extraction at `level` and returns the triangles in the output space (`render_origin` + this = world).
    pub fn readback_mesh(&self, rd: &RenderDevice, level: f32) -> Result<(IsoMesh, IsoStats), String> {
        let mut enc = rd.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("iso extract") });
        self.extract(rd, &mut enc, level);
        rd.queue.submit([enc.finish()]);
        let stats = self.read_stats(rd)?;
        let mut mesh = IsoMesh::default();
        if stats.triangles > 0 {
            let raw = read_buffer(rd, &self.tris, stats.triangles as u64 * 3 * VERTEX_STRIDE)?;
            let f: Vec<f32> = bytemuck::pod_collect_to_vec(&raw);
            // per vertex: position (xyz) and scalar, normal (xyz) and color
            for t in f.chunks_exact(24) {
                mesh.positions.push([[t[0], t[1], t[2]], [t[8], t[9], t[10]], [t[16], t[17], t[18]]]);
                mesh.normals.push([[t[4], t[5], t[6]], [t[12], t[13], t[14]], [t[20], t[21], t[22]]]);
            }
        }
        Ok((mesh, stats))
    }

    /// The triangles of the surface at `level` for the BVH of the path tracer: positions only, in the output space.
    pub fn readback_triangles(&self, rd: &RenderDevice, level: f32) -> Result<Vec<[[f32; 3]; 3]>, String> {
        Ok(self.readback_mesh(rd, level)?.0.positions)
    }

    pub fn space(&self) -> &IsoSpace {
        &self.space
    }
}

// ------------------------------------------------------------------------------------------------ MS

/// The mesh-shader wrapper: renders the surface straight to the rasterizer.
pub struct IsoMs {
    pipeline: wgpu::RenderPipeline,
    bind: wgpu::BindGroup,
    frag_bind: wgpu::BindGroup,
    params: wgpu::Buffer,
    stats: wgpu::Buffer,
    space: IsoSpace,
    n: [u32; 3],
    nb: [u32; 3],
    grid: (u32, u32),
}

impl IsoMs {
    pub fn new(
        rd: &RenderDevice,
        frame: &FrameUniforms,
        vol: &VolumeGpu,
        space: IsoSpace,
        color: wgpu::TextureFormat,
        depth: wgpu::TextureFormat,
        samples: u32,
    ) -> Result<Self, String> {
        if !rd.request.mesh_shaders {
            return Err("the device was created without mesh shaders".into());
        }
        let grid = mesh_grid(rd, n_bricks(vol))
            .ok_or_else(|| format!("{} bricks exceed the mesh-shader dispatch limits", n_bricks(vol)))?;
        let task_mesh = wgpu::ShaderStages::TASK | wgpu::ShaderStages::MESH;
        let mut entries = vec![wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: task_mesh,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }];
        entries.extend(volume_layout_entries(task_mesh));
        entries.push(rw_storage(9, wgpu::ShaderStages::TASK));
        let bgl = rd.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("iso ms bgl"),
            entries: &entries,
        });
        let frag = FragGroup::new(rd);
        let layout = rd.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("iso ms layout"),
            bind_group_layouts: &[Some(&bgl), Some(&frag.layout)],
            immediate_size: 0,
        });
        let params = buffer_empty(
            rd,
            "iso ms params",
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            std::mem::size_of::<McParams>() as u64,
        );
        let stats = buffer_empty(
            rd,
            "iso ms stats",
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            16,
        );
        let mut bind_entries = vec![wgpu::BindGroupEntry { binding: 0, resource: frame.params.as_entire_binding() }];
        bind_entries.extend(volume_bind_entries(&params, vol));
        bind_entries.push(wgpu::BindGroupEntry { binding: 9, resource: stats.as_entire_binding() });
        let bind = rd.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("iso ms bind"),
            layout: &bgl,
            entries: &bind_entries,
        });
        let frag_bind = frag.bind(rd, frame);
        let src =
            format!("enable wgpu_mesh_shader;\n{}", source(&[DRAW_WGSL, MC_COMMON_WGSL, MC_MS_WGSL, &frag_wgsl()]));
        let pipeline = mesh_pipeline(rd, "mc_ms", src, &layout, Some("mc_ts"), "mc_ms", color, depth, samples)?;
        Ok(Self { pipeline, bind, frag_bind, params, stats, space, n: vol.n, nb: vol.nb, grid })
    }

    /// Records the render pass of the surface at `level` into `color` (resolved into `resolve` when multisampled) and
    /// `depth`. The parameters are written to the queue now.
    pub fn record(
        &self,
        rd: &RenderDevice,
        enc: &mut wgpu::CommandEncoder,
        color: &wgpu::TextureView,
        resolve: Option<&wgpu::TextureView>,
        depth: &wgpu::TextureView,
        clear: wgpu::Color,
        level: f32,
    ) {
        rd.queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&self.space.params(self.n, self.nb, 0, level)));
        rd.queue.write_buffer(&self.stats, 0, bytemuck::cast_slice(&[0u32; 4]));
        let mut p = begin_draw_pass(enc, "iso ms draw", color, resolve, depth, clear);
        p.set_pipeline(&self.pipeline);
        p.set_bind_group(0, &self.bind, &[]);
        p.set_bind_group(1, &self.frag_bind, &[]);
        p.draw_mesh_tasks(self.grid.0, self.grid.1, 1);
    }

    /// Cells with a crossing in the last frame.
    pub fn read_cells(&self, rd: &RenderDevice) -> Result<u32, String> {
        let raw = read_buffer(rd, &self.stats, 16)?;
        Ok(bytemuck::pod_collect_to_vec::<u8, u32>(&raw)[0])
    }
}

// ------------------------------------------------------------------------------------------------ CPU reference

/// The surface `values = level` of `g` on the CPU: marching tetrahedra as `isosurface` in `app/cfd3d.rs` on the grid of the
/// volume contract (a cell with a NaN sample is skipped, a NaN neighbor counts as equal to the center in the gradient).
/// Positions are relative to `render_origin` (world). No triangle cap.
pub fn cpu_isosurface(g: &VolumeGrid, level: f32, render_origin: [f64; 3]) -> IsoMesh {
    const TETS: [[usize; 4]; 6] = [[0, 1, 3, 7], [0, 3, 2, 7], [0, 2, 6, 7], [0, 6, 4, 7], [0, 4, 5, 7], [0, 5, 1, 7]];
    let n = g.n.map(|x| x as usize);
    let mut mesh = IsoMesh::default();
    if n[0] < 2 || n[1] < 2 || n[2] < 2 {
        return mesh;
    }
    let id = |q: [usize; 3]| (q[2] * n[1] + q[1]) * n[0] + q[0];
    let node =
        |q: [usize; 3]| -> [f64; 3] { [0, 1, 2].map(|a| g.lo[a] + (q[a] as f64 + 0.5) * g.h[a] - render_origin[a]) };
    let grad = |q: [usize; 3]| -> [f64; 3] {
        let vc = g.values[id(q)];
        [0, 1, 2].map(|a| {
            let (mut lo, mut hi) = (q, q);
            lo[a] = q[a].saturating_sub(1);
            hi[a] = (q[a] + 1).min(n[a] - 1);
            let (mut vl, mut vh) = (g.values[id(lo)], g.values[id(hi)]);
            if vl.is_nan() {
                vl = vc;
            }
            if vh.is_nan() {
                vh = vc;
            }
            (vh - vl) as f64 / ((hi[a] - lo[a]).max(1) as f64 * g.h[a])
        })
    };
    // vertex on the edge between the corners a and b of a cell: (position, gradient)
    let vertex = |cell: [usize; 3], a: usize, b: usize, vals: &[f32; 8]| -> ([f32; 3], [f32; 3]) {
        let (a, b) = if a <= b { (a, b) } else { (b, a) };
        let q = |c: usize| [cell[0] + (c & 1), cell[1] + ((c >> 1) & 1), cell[2] + ((c >> 2) & 1)];
        let (va, vb) = (vals[a], vals[b]);
        let t = if (vb - va).abs() > 1e-30 { ((level - va) / (vb - va)).clamp(0.0, 1.0) as f64 } else { 0.5 };
        let (pa, pb, ga, gb) = (node(q(a)), node(q(b)), grad(q(a)), grad(q(b)));
        (
            [0, 1, 2].map(|k| (pa[k] + t * (pb[k] - pa[k])) as f32),
            [0, 1, 2].map(|k| (ga[k] + t * (gb[k] - ga[k])) as f32),
        )
    };
    for k in 0..n[2] - 1 {
        for j in 0..n[1] - 1 {
            for i in 0..n[0] - 1 {
                let cell = [i, j, k];
                let vals: [f32; 8] =
                    std::array::from_fn(|b| g.values[id([i + (b & 1), j + ((b >> 1) & 1), k + ((b >> 2) & 1)])]);
                if vals.iter().any(|v| v.is_nan()) {
                    continue;
                }
                let inside: [bool; 8] = vals.map(|v| v >= level);
                if inside.iter().all(|x| *x) || inside.iter().all(|x| !*x) {
                    continue;
                }
                for t in TETS {
                    let ins: Vec<usize> = t.iter().copied().filter(|q| inside[*q]).collect();
                    let out: Vec<usize> = t.iter().copied().filter(|q| !inside[*q]).collect();
                    let mut push = |v: [([f32; 3], [f32; 3]); 3]| {
                        mesh.positions.push([v[0].0, v[1].0, v[2].0]);
                        mesh.normals.push([v[0].1, v[1].1, v[2].1]);
                    };
                    match ins.len() {
                        1 | 3 => {
                            let (lone, rest) = if ins.len() == 1 { (ins[0], out) } else { (out[0], ins) };
                            push([
                                vertex(cell, lone, rest[0], &vals),
                                vertex(cell, lone, rest[1], &vals),
                                vertex(cell, lone, rest[2], &vals),
                            ]);
                        }
                        2 => {
                            let a = vertex(cell, ins[0], out[0], &vals);
                            let b = vertex(cell, ins[0], out[1], &vals);
                            let e = vertex(cell, ins[1], out[1], &vals);
                            let f = vertex(cell, ins[1], out[0], &vals);
                            push([a, b, e]);
                            push([a, e, f]);
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    mesh
}

/// Area of a triangle set.
pub fn area(tris: &[[[f32; 3]; 3]]) -> f64 {
    tris.iter()
        .map(|t| {
            let ab = [0, 1, 2].map(|k| (t[1][k] - t[0][k]) as f64);
            let ac = [0, 1, 2].map(|k| (t[2][k] - t[0][k]) as f64);
            let c = [ab[1] * ac[2] - ab[2] * ac[1], ab[2] * ac[0] - ab[0] * ac[2], ab[0] * ac[1] - ab[1] * ac[0]];
            0.5 * (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt()
        })
        .sum()
}

/// How two triangle sets (the GPU surface and the CPU one) agree.
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct IsoCompare {
    pub gpu_triangles: usize,
    pub cpu_triangles: usize,
    /// CPU triangles with a GPU triangle at the same place (centroid within the tolerance), each GPU one used once
    pub matched: usize,
    pub unmatched_cpu: usize,
    pub unmatched_gpu: usize,
    /// largest vertex distance and normal component difference over the matched triangles
    pub max_position_diff: f64,
    pub max_normal_diff: f64,
    pub area_gpu: f64,
    pub area_cpu: f64,
    pub area_rel_diff: f64,
}

/// Matches the triangles of `cpu` to those of `gpu` (same centroid within `tol`, then compared corner by corner: both stages
/// order the corners the same way). The order of the triangles in the lists is free.
pub fn compare_meshes(gpu: &IsoMesh, cpu: &IsoMesh, tol: f64) -> IsoCompare {
    let centroid =
        |t: &[[f32; 3]; 3]| -> [f64; 3] { [0, 1, 2].map(|k| (t[0][k] as f64 + t[1][k] as f64 + t[2][k] as f64) / 3.0) };
    let cell = (tol * 4.0).max(1e-9);
    let key = |c: [f64; 3]| -> [i64; 3] { c.map(|v| (v / cell).floor() as i64) };
    let mut buckets: HashMap<[i64; 3], Vec<usize>> = HashMap::new();
    for (i, t) in gpu.positions.iter().enumerate() {
        buckets.entry(key(centroid(t))).or_default().push(i);
    }
    let mut used = vec![false; gpu.positions.len()];
    let mut out = IsoCompare {
        gpu_triangles: gpu.positions.len(),
        cpu_triangles: cpu.positions.len(),
        area_gpu: area(&gpu.positions),
        area_cpu: area(&cpu.positions),
        ..Default::default()
    };
    for (ci, ct) in cpu.positions.iter().enumerate() {
        let c = centroid(ct);
        let k = key(c);
        let mut best: Option<(usize, f64)> = None;
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let Some(list) = buckets.get(&[k[0] + dx, k[1] + dy, k[2] + dz]) else { continue };
                    for &gi in list.iter().filter(|g| !used[**g]) {
                        let g = centroid(&gpu.positions[gi]);
                        let d = ((g[0] - c[0]).powi(2) + (g[1] - c[1]).powi(2) + (g[2] - c[2]).powi(2)).sqrt();
                        if d <= tol && best.is_none_or(|b| d < b.1) {
                            best = Some((gi, d));
                        }
                    }
                }
            }
        }
        match best {
            Some((gi, _)) => {
                used[gi] = true;
                out.matched += 1;
                for v in 0..3 {
                    for a in 0..3 {
                        out.max_position_diff =
                            out.max_position_diff.max((gpu.positions[gi][v][a] - ct[v][a]).abs() as f64);
                        out.max_normal_diff =
                            out.max_normal_diff.max((gpu.normals[gi][v][a] - cpu.normals[ci][v][a]).abs() as f64);
                    }
                }
            }
            None => out.unmatched_cpu += 1,
        }
    }
    out.unmatched_gpu = used.iter().filter(|u| !**u).count();
    out.area_rel_diff = (out.area_gpu - out.area_cpu).abs() / out.area_cpu.max(1e-30);
    out
}
