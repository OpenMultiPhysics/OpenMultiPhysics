//! MS geometry path: a task shader culls meshlets and a mesh shader emits the triangles of the visible ones straight
//! to the rasterizer (no vertex or index buffers). Requires `EXPERIMENTAL_MESH_SHADER`.
//!
//! `iso.rs` and `expand.rs` hold the other mesh-shader stages. Together with this file they are the only ones that call
//! `create_mesh_pipeline` and `draw_mesh_tasks`.

use super::cx::begin_draw_pass;
use super::{COMMON_WGSL, DRAW_WGSL, FRAG_WGSL, FrameUniforms, GeoGpu, source};
use crate::device::RenderDevice;
use crate::util::{buffer_empty, read_buffer, with_error_scopes};
use std::borrow::Cow;

const MS_WGSL: &str = include_str!("../shaders/geom_ms.wgsl");
const TASK_GROUP: u32 = 32;

/// The fragment stage of a mesh-shader module reads the camera uniform (light) and the colormap from their own bind group
/// (group 1, fragment stage only). Sharing group 0 with the task and mesh stages makes the Metal backend hand those stages
/// unbound buffers (the task shader then sees an all-zero uniform and culls everything).
pub struct FragGroup {
    pub layout: wgpu::BindGroupLayout,
}

impl FragGroup {
    pub fn new(rd: &RenderDevice) -> Self {
        let uniform = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        Self {
            layout: rd.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("mesh fragment bgl"),
                entries: &[uniform(0), uniform(1)],
            }),
        }
    }

    /// The group for the buffers of `frame`.
    pub fn bind(&self, rd: &RenderDevice, frame: &FrameUniforms) -> wgpu::BindGroup {
        rd.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mesh fragment bind"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: frame.params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: frame.lut.as_entire_binding() },
            ],
        })
    }
}

/// `FRAG_WGSL` for a mesh-shader module: the same fragment stage reading its uniform and colormap from group 1 (see
/// [`FragGroup`]). Follows `DRAW_WGSL`.
pub fn frag_wgsl() -> String {
    const HEAD: &str = "@group(1) @binding(0) var<uniform> FG: GeoParams;
@group(1) @binding(1) var<uniform> flut: array<vec4<f32>, 256>;
fn frag_field_color(t_in: f32) -> vec3<f32> {
    let x = clamp(t_in, 0.0, 1.0) * 255.0;
    let i = min(u32(x), 254u);
    return mix(flut[i].xyz, flut[i + 1u].xyz, x - f32(i));
}
fn frag_light() -> vec3<f32> {
    return FG.light.xyz;
}
";
    format!("{HEAD}{}", FRAG_WGSL.replace("field_color(", "frag_field_color(").replace("light_dir()", "frag_light()"))
}

/// Compiles `src` (WGSL with `enable wgpu_mesh_shader;` in front) and builds a mesh pipeline with the standard depth test and
/// the shared fragment stage `fs_main`. `task` is the entry point of the task stage, if any.
pub fn mesh_pipeline(
    rd: &RenderDevice,
    label: &str,
    src: String,
    layout: &wgpu::PipelineLayout,
    task: Option<&str>,
    mesh: &str,
    color: wgpu::TextureFormat,
    depth: wgpu::TextureFormat,
    samples: u32,
) -> Result<wgpu::RenderPipeline, String> {
    with_error_scopes(rd, || {
        // SAFETY of the mesh shader features: see `gpu_caps::device_descriptor`.
        let module = rd.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(Cow::Owned(src)),
        });
        rd.device.create_mesh_pipeline(&wgpu::MeshPipelineDescriptor {
            label: Some(label),
            layout: Some(layout),
            task: task.map(|entry| wgpu::TaskState {
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
            }),
            mesh: wgpu::MeshState { module: &module, entry_point: Some(mesh), compilation_options: Default::default() },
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
                module: &module,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview: None,
            cache: None,
        })
    })
    .map_err(|e| format!("{label}: {e}"))
}

/// Grid of mesh-shader workgroups for `n` groups: one dimension up to 65535, then two (the shader recovers the group as
/// `wid.x + wid.y * 65535`). `None` when the device cannot dispatch that many.
pub fn mesh_grid(rd: &RenderDevice, n: u32) -> Option<(u32, u32)> {
    const ROW: u32 = 65535;
    let lim = &rd.caps.mesh_limits;
    let (x, y) = if n <= ROW { (n.max(1), 1) } else { (ROW, n.div_ceil(ROW)) };
    let per_dim = lim.max_task_workgroups_per_dimension.min(lim.max_mesh_workgroups_per_dimension);
    (x <= per_dim && y <= per_dim).then_some((x, y))
}

pub struct Ms {
    pipeline: wgpu::RenderPipeline,
    bind: wgpu::BindGroup,
    frag_bind: wgpu::BindGroup,
    stats: wgpu::Buffer,
    n_meshlets: u32,
}

impl Ms {
    /// Builds the pipeline from the WGSL mesh shaders (translated by naga to the backend's language).
    pub fn new(
        rd: &RenderDevice,
        geo: &GeoGpu,
        color: wgpu::TextureFormat,
        depth: wgpu::TextureFormat,
    ) -> Result<Self, String> {
        Self::new_msaa(rd, geo, color, depth, 1)
    }

    /// As [`new`](Self::new) for multisampled targets.
    pub fn new_msaa(
        rd: &RenderDevice,
        geo: &GeoGpu,
        color: wgpu::TextureFormat,
        depth: wgpu::TextureFormat,
        samples: u32,
    ) -> Result<Self, String> {
        if !rd.request.mesh_shaders {
            return Err("the device was created without mesh shaders".into());
        }
        let mut entries = GeoGpu::common_layout_entries(wgpu::ShaderStages::TASK | wgpu::ShaderStages::MESH);
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: 9,
            visibility: wgpu::ShaderStages::TASK,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        });
        let bgl = rd
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("ms bgl"), entries: &entries });
        let frag = FragGroup::new(rd);
        let layout = rd.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ms layout"),
            bind_group_layouts: &[Some(&bgl), Some(&frag.layout)],
            immediate_size: 0,
        });
        let stats = buffer_empty(
            rd,
            "ms stats",
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            16,
        );
        let mut bind_entries = geo.common_bind_entries();
        bind_entries.push(wgpu::BindGroupEntry { binding: 9, resource: stats.as_entire_binding() });
        let bind = rd.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ms bind"),
            layout: &bgl,
            entries: &bind_entries,
        });
        let frag_bind = frag.bind(rd, &geo.frame());
        let src = format!("enable wgpu_mesh_shader;\n{}", source(&[DRAW_WGSL, COMMON_WGSL, MS_WGSL, &frag_wgsl()]));
        let pipeline = mesh_pipeline(rd, "geom_ms", src, &layout, Some("ts_main"), "ms_main", color, depth, samples)?;
        Ok(Self { pipeline, bind, frag_bind, stats, n_meshlets: geo.n_meshlets })
    }

    /// Records one frame into `color` / `depth`.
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
        rd.queue.write_buffer(&self.stats, 0, bytemuck::cast_slice(&[0u32; 4]));
        let mut p = begin_draw_pass(enc, "ms draw", color, resolve, depth, clear);
        p.set_pipeline(&self.pipeline);
        p.set_bind_group(0, &self.bind, &[]);
        p.set_bind_group(1, &self.frag_bind, &[]);
        p.draw_mesh_tasks(self.n_meshlets.div_ceil(TASK_GROUP), 1, 1);
    }

    /// Visible meshlets of the last frame.
    pub fn read_visible(&self, rd: &RenderDevice) -> Result<u32, String> {
        let raw = read_buffer(rd, &self.stats, 16)?;
        Ok(bytemuck::pod_collect_to_vec::<u8, u32>(&raw)[0])
    }
}

/// MSL of the passthrough probe: one mesh threadgroup of three threads emits one orange triangle (no task stage, no
/// bindings). It shows whether hand-written MSL reaches the mesh pipeline when WGSL is not enough.
#[cfg(target_os = "macos")]
const PROBE_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct V { float4 position [[position]]; float4 color; };
using M = metal::mesh<V, void, 3, 1, metal::topology::triangle>;
[[mesh, max_total_threads_per_threadgroup(3)]]
void ms_pass(M m, uint tid [[thread_index_in_threadgroup]]) {
    const float2 p[3] = { float2(-0.5, -0.5), float2(0.5, -0.5), float2(0.0, 0.5) };
    if (tid < 3) {
        V v;
        v.position = float4(p[tid], 0.0, 1.0);
        v.color = float4(1.0, 0.5, 0.0, 1.0);
        m.set_vertex(tid, v);
        m.set_index(tid, tid);
    }
    if (tid == 0) {
        m.set_primitive_count(1);
    }
}
fragment float4 fs_pass(V in [[stage_in]]) { return in.color; }
"#;

/// Draws one triangle through an MSL mesh + fragment passthrough module and returns the centre pixel (RGBA8).
/// `Err` says why the path is not usable (no feature, pipeline rejected, wrong pixel).
#[cfg(target_os = "macos")]
pub fn passthrough_probe(rd: &RenderDevice) -> Result<[u8; 4], String> {
    use wgpu::PassthroughShaderEntryPoint as EntryPoint;
    if !rd.request.passthrough_shaders || !rd.request.mesh_shaders {
        return Err("device created without mesh shaders and passthrough shaders".into());
    }
    let size = 64u32;
    let fmt = wgpu::TextureFormat::Rgba8Unorm;
    let tex = rd.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("passthrough probe"),
        size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: fmt,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = tex.create_view(&Default::default());
    let layout = rd.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("probe layout"),
        bind_group_layouts: &[],
        immediate_size: 0,
    });
    let pipeline = with_error_scopes(rd, || {
        // SAFETY: the MSL above is a fixed, valid program; the module is used by one pipeline only.
        let module = unsafe {
            rd.device.create_shader_module_passthrough(wgpu::ShaderModuleDescriptorPassthrough {
                label: Some("probe msl"),
                entry_points: Cow::Owned(vec![
                    EntryPoint { name: Cow::Borrowed("ms_pass"), workgroup_size: (3, 1, 1) },
                    EntryPoint { name: Cow::Borrowed("fs_pass"), workgroup_size: (1, 1, 1) },
                ]),
                msl: Some(Cow::Borrowed(PROBE_MSL)),
                ..Default::default()
            })
        };
        rd.device.create_mesh_pipeline(&wgpu::MeshPipelineDescriptor {
            label: Some("probe pipeline"),
            layout: Some(&layout),
            task: None,
            mesh: wgpu::MeshState {
                module: &module,
                entry_point: Some("ms_pass"),
                compilation_options: Default::default(),
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_pass"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: fmt,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview: None,
            cache: None,
        })
    })?;
    let mut enc = rd.device.create_command_encoder(&Default::default());
    {
        let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("probe"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        p.set_pipeline(&pipeline);
        p.draw_mesh_tasks(1, 1, 1);
    }
    let staging = buffer_empty(
        rd,
        "probe readback",
        wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        256 * size as u64,
    );
    enc.copy_texture_to_buffer(
        tex.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: Some(size) },
        },
        wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 1 },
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
    let o = (size / 2) as usize * 256 + (size / 2) as usize * 4;
    let px = [view[o], view[o + 1], view[o + 2], view[o + 3]];
    if px[0] < 250 || (px[1] as i32 - 128).abs() > 3 || px[2] > 3 {
        return Err(format!("the centre pixel is {px:?}, expected about [255, 128, 0, 255]"));
    }
    Ok(px)
}

#[cfg(not(target_os = "macos"))]
pub fn passthrough_probe(_rd: &RenderDevice) -> Result<[u8; 4], String> {
    Err("the MSL probe only exists on macOS".into())
}
