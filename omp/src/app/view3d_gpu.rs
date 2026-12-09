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
use rayon::prelude::*;
use std::sync::{Arc, Mutex, OnceLock};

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

fn bytes<T: Copy>(v: &[T]) -> &[u8] {
    // SAFETY: called with the #[repr(C)] vertex / uniform structs below, made of 4-byte fields only
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

#[repr(C)]
#[derive(Clone, Copy)]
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
}

/// Triangle vertex: position (points, from the view's corner), camera depth, color, component.
#[repr(C)]
#[derive(Clone, Copy)]
struct TriV {
    p: [f32; 2],
    z: f32,
    c: [u8; 4],
    id: u32,
}

/// Sphere instance: center (camera coordinates) and radius, body axes, screen bounds, octant colors.
#[repr(C)]
#[derive(Clone, Copy)]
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
#[derive(Clone, Copy)]
struct SegI {
    ab: [f32; 4],
    z: [f32; 2],
    r: f32,
    c: [u8; 4],
    id: u32,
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
};
@group(0) @binding(0) var<uniform> u: U;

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
    let n = h.xyz;
    let odd = ((dot(n, i.ax) < 0.0) != (dot(n, i.ay) < 0.0)) != (dot(n, i.az) < 0.0);
    let d = min(abs(dot(n, u.light.xyz)) / i.c.w, 1.0);
    let lum = 0.32 + 0.6 * d + 0.12 * pow(d, 24.0);
    var o: SphFrag;
    o.color = vec4<f32>(select(i.col0, i.col1, odd) * lum, 1.0);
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
"#;

struct Pipes {
    layout: wgpu::BindGroupLayout,
    samples: u32,
    tri: wgpu::RenderPipeline,
    tri_a: wgpu::RenderPipeline,
    tri_id: wgpu::RenderPipeline,
    sph: wgpu::RenderPipeline,
    sph_id: wgpu::RenderPipeline,
    seg: wgpu::RenderPipeline,
    seg_id: wgpu::RenderPipeline,
}

impl Pipes {
    fn new(rs: &RenderState) -> Result<Self, String> {
        let dev = &rs.device;
        let ms4 = |f: wgpu::TextureFormat| rs.adapter.get_texture_format_features(f).flags.sample_count_supported(4);
        let samples = if ms4(COLOR) && ms4(DEPTH) { 4 } else { 1 };
        let scope = dev.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("view3d"), source: wgpu::ShaderSource::Wgsl(SHADER.into()) });
        let layout = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("view3d"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            }],
        });
        let pl = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("view3d"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let tri_attr = wgpu::vertex_attr_array![0 => Float32x2, 1 => Float32, 2 => Unorm8x4, 3 => Uint32];
        let sph_attr = wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x3, 2 => Float32x3, 3 => Float32x3, 4 => Float32x4, 5 => Unorm8x4, 6 => Unorm8x4, 7 => Uint32];
        let seg_attr = wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x2, 2 => Float32, 3 => Unorm8x4, 4 => Uint32];
        let tri_buf = wgpu::VertexBufferLayout { array_stride: size_of::<TriV>() as u64, step_mode: wgpu::VertexStepMode::Vertex, attributes: &tri_attr };
        let sph_buf = wgpu::VertexBufferLayout { array_stride: size_of::<SphI>() as u64, step_mode: wgpu::VertexStepMode::Instance, attributes: &sph_attr };
        let seg_buf = wgpu::VertexBufferLayout { array_stride: size_of::<SegI>() as u64, step_mode: wgpu::VertexStepMode::Instance, attributes: &seg_attr };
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
        let tri = make(P { vs: "tri_vs", fs: "tri_fs", buf: &tri_buf, format: COLOR, blend: None, samples, write: true, cmp: Greater });
        let tri_a = make(P { vs: "tri_vs", fs: "tri_a_fs", buf: &tri_buf, format: COLOR, blend: Some(wgpu::BlendState::ALPHA_BLENDING), samples, write: false, cmp: Greater });
        let tri_id = make(P { vs: "tri_vs", fs: "tri_id_fs", buf: &tri_buf, format: ID, blend: None, samples: 1, write: true, cmp: Greater });
        let sph = make(P { vs: "sph_vs", fs: "sph_fs", buf: &sph_buf, format: COLOR, blend: None, samples, write: true, cmp: Greater });
        let sph_id = make(P { vs: "sph_vs", fs: "sph_id_fs", buf: &sph_buf, format: ID, blend: None, samples: 1, write: true, cmp: Greater });
        let seg = make(P { vs: "seg_vs", fs: "seg_fs", buf: &seg_buf, format: COLOR, blend: Some(wgpu::BlendState::ALPHA_BLENDING), samples, write: false, cmp: GreaterEqual });
        let seg_id = make(P { vs: "seg_id_vs", fs: "seg_id_fs", buf: &seg_buf, format: ID, blend: None, samples: 1, write: true, cmp: GreaterEqual });
        if let Some(e) = block_on(scope.pop()).flatten() {
            return Err(e.to_string());
        }
        Ok(Pipes { layout, samples, tri, tri_a, tri_id, sph, sph_id, seg, seg_id })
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
            self.buf = Some(dev.create_buffer(&wgpu::BufferDescriptor { label: Some("view3d"), size: cap, usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }));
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
    bind: wgpu::BindGroup,
    tri: Buf,
    sph: Buf,
    seg: Buf,
    readback: wgpu::Buffer,
}

impl Res {
    fn new(g: &Gpu) -> Self {
        let dev = &g.rs.device;
        let ubuf = dev.create_buffer(&wgpu::BufferDescriptor { label: Some("view3d uniforms"), size: size_of::<Uniforms>() as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let bind = dev.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("view3d"), layout: &g.p.layout, entries: &[wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() }] });
        let readback = dev.create_buffer(&wgpu::BufferDescriptor { label: Some("view3d pick"), size: 256, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        Res { ubuf, bind, tri: Buf::default(), sph: Buf::default(), seg: Buf::default(), readback }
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
        let tex = |label: &str, format: wgpu::TextureFormat, samples: u32, usage: wgpu::TextureUsages, view_formats: &[wgpu::TextureFormat]| {
            dev.create_texture(&wgpu::TextureDescriptor { label: Some(label), size, mip_level_count: 1, sample_count: samples, dimension: wgpu::TextureDimension::D2, format, usage, view_formats })
        };
        let att = wgpu::TextureUsages::RENDER_ATTACHMENT;
        let s = g.p.samples;
        let color = tex("view3d color", COLOR, 1, att | wgpu::TextureUsages::TEXTURE_BINDING, &[]).create_view(&Default::default());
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

/// Renders the components and depths of the surfaces into the picking target.
fn id_pass(enc: &mut wgpu::CommandEncoder, g: &Gpu, t: &Targets, res: &Res, counts: [u32; 3]) {
    let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("view3d pick"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: &t.id,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: BG_ID as f64, g: 0.0, b: 0.0, a: 0.0 }), store: wgpu::StoreOp::Store },
        })],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &t.depth1, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Discard }), stencil_ops: None }),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_bind_group(0, &res.bind, &[]);
    draw(&mut pass, &g.p.tri_id, &res.tri, counts[0], false);
    draw(&mut pass, &g.p.sph_id, &res.sph, counts[1], true);
    draw(&mut pass, &g.p.seg_id, &res.seg, counts[2], true);
}

impl GpuView {
    /// Renders `sc` (view corner `origin`, w × h pixels, `px` pixels per point); returns the egui
    /// texture of the image.
    pub fn render(&mut self, sc: &Scene, origin: Pos2, w: u32, h: u32, px: f32, bg: Color32) -> Result<egui::TextureId, String> {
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
        let vertices = |blend: bool| -> Vec<TriV> {
            sc.tris
                .par_iter()
                .filter(|t| t.blend == blend)
                .flat_map_iter(|t| {
                    (0..3).map(move |k| {
                        let [r, g, b, a] = t.colors[k].to_srgba_unmultiplied();
                        TriV { p: [t.p[k].x - o.x, t.p[k].y - o.y], z: t.d[k].max(1e-6), c: [r, g, b, if blend { a } else { 255 }], id: t.comp }
                    })
                })
                .collect()
        };
        let mut tris = vertices(false);
        let n_opaque = tris.len();
        // translucent triangles last, far to near, so overlapping slices blend in order
        let mut blended: Vec<[TriV; 3]> = vertices(true).chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
        blended.sort_by(|a, b| b.iter().map(|v| v.z).sum::<f32>().total_cmp(&a.iter().map(|v| v.z).sum::<f32>()));
        tris.extend(blended.iter().flatten().copied());
        self.n_blend = (tris.len() - n_opaque) as u32;
        let rgb = |c: [f32; 3]| [c[0].clamp(0.0, 255.0) as u8, c[1].clamp(0.0, 255.0) as u8, c[2].clamp(0.0, 255.0) as u8, 255];
        let sph: Vec<SphI> = sc
            .spheres
            .par_iter()
            .map(|s| SphI {
                c: [s.c[0], s.c[1], s.c[2], s.r],
                ax: s.axes[0],
                ay: s.axes[1],
                az: s.axes[2],
                b: [s.bounds.min.x - o.x, s.bounds.min.y - o.y, s.bounds.max.x - o.x, s.bounds.max.y - o.y],
                c0: rgb(s.colors[0]),
                c1: rgb(s.colors[1]),
                id: s.comp,
            })
            .collect();
        let seg: Vec<SegI> = sc.segs.par_iter().map(|s| SegI { ab: [s.a.x - o.x, s.a.y - o.y, s.b.x - o.x, s.b.y - o.y], z: [s.za.max(1e-6), s.zb.max(1e-6)], r: (s.r * px).max(0.5), c: s.rgba, id: s.id }).collect();
        res.tri.upload(dev, q, bytes(&tris));
        res.sph.upload(dev, q, bytes(&sph));
        res.seg.upload(dev, q, bytes(&seg));
        self.counts = [n_opaque as u32, sph.len() as u32, seg.len() as u32];
        let cam = sc.cam;
        let light = [cam.r, cam.u, cam.f].map(|a| (a[0] * sc.light[0] + a[1] * sc.light[1] + a[2] * sc.light[2]) as f32);
        let ortho_scale = if cam.ortho { cam.ortho_scale as f32 } else { 0.0 };
        let ortho_inv_far = if cam.ortho { cam.ortho_inv_far as f32 } else { 0.0 };
        let un = Uniforms { size: [w as f32 / px, h as f32 / px], center: [cam.c.x - o.x, cam.c.y - o.y], light: [light[0], light[1], light[2], 0.0], focal: cam.focal as f32, near: NEAR_Z, px, ortho_scale, ortho_inv_far, pad0: 0.0, pad1: 0.0, pad2: 0.0 };
        q.write_buffer(&res.ubuf, 0, bytes(std::slice::from_ref(&un)));

        let Some(t) = self.t.as_ref() else { return Err("no render target".into()) };
        let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("view3d") });
        {
            let (view, resolve) = match &t.color_ms {
                Some(ms) => (ms, Some(&t.color)),
                None => (&t.color, None),
            };
            let clear = wgpu::Color { r: bg.r() as f64 / 255.0, g: bg.g() as f64 / 255.0, b: bg.b() as f64 / 255.0, a: 1.0 };
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("view3d"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment { view, depth_slice: None, resolve_target: resolve, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(clear), store: wgpu::StoreOp::Store } })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &t.depth, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Discard }), stencil_ops: None }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, &res.bind, &[]);
            draw(&mut pass, &g.p.tri, &res.tri, self.counts[0], false);
            draw(&mut pass, &g.p.sph, &res.sph, self.counts[1], true);
            if self.n_blend > 0 {
                if let Some(b) = &res.tri.buf {
                    pass.set_pipeline(&g.p.tri_a);
                    pass.set_vertex_buffer(0, b.slice(..));
                    pass.draw(self.counts[0]..self.counts[0] + self.n_blend, 0..1);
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
        let st = *self.pick.lock().unwrap();
        match st {
            PickState::Mapped(px, py, generation) => {
                let v = res.readback.get_mapped_range(0..8).ok().map(|b| (u32::from_le_bytes([b[0], b[1], b[2], b[3]]), f32::from_bits(u32::from_le_bytes([b[4], b[5], b[6], b[7]]))));
                res.readback.unmap();
                if let Some((id, z)) = v {
                    self.last = Some((px, py, generation, id, z));
                }
                *self.pick.lock().unwrap() = PickState::Idle;
            }
            PickState::Failed => *self.pick.lock().unwrap() = PickState::Idle,
            _ => {}
        }
        let pending = matches!(*self.pick.lock().unwrap(), PickState::Pending);
        let fresh = self.last.is_some_and(|l| l.0 == x && l.1 == y && l.2 == self.generation);
        if !pending && !fresh && x < t.w && y < t.h {
            let scope = dev.push_error_scope(wgpu::ErrorFilter::Validation);
            let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("view3d pick") });
            if self.id_dirty {
                id_pass(&mut enc, g, t, res, self.counts);
                self.id_dirty = false;
            }
            enc.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo { texture: &t.id_tex, mip_level: 0, origin: wgpu::Origin3d { x, y, z: 0 }, aspect: wgpu::TextureAspect::All },
                wgpu::TexelCopyBufferInfo { buffer: &res.readback, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: Some(1) } },
                wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            );
            g.rs.queue.submit([enc.finish()]);
            let generation = self.generation;
            *self.pick.lock().unwrap() = PickState::Pending;
            let st = self.pick.clone();
            res.readback.map_async(wgpu::MapMode::Read, 0..8, move |r| {
                *st.lock().unwrap() = if r.is_ok() { PickState::Mapped(x, y, generation) } else { PickState::Failed };
            });
            if block_on(scope.pop()).flatten().is_some() {
                *self.pick.lock().unwrap() = PickState::Idle;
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
    fn new(dev: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("view3d live blit"), source: wgpu::ShaderSource::Wgsl(BLIT.into()) });
        let layout = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("view3d live blit"),
            entries: &[
                wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
            ],
        });
        let pl = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("view3d live blit"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let pipe = dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("view3d live blit"),
            layout: Some(&pl),
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format, blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING), write_mask: wgpu::ColorWrites::ALL })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let sampler = dev.create_sampler(&wgpu::SamplerDescriptor { mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, ..Default::default() });
        Blit { layout, pipe, sampler }
    }

    fn bind(&self, dev: &wgpu::Device, view: &wgpu::TextureView) -> wgpu::BindGroup {
        dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("view3d live blit"),
            layout: &self.layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(view) }, wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sampler) }],
        })
    }
}

/// The live renderer of one 3D view and what the last frame left of it.
#[derive(Default)]
struct Slot {
    r: Option<LiveRenderer>,
    bind: Option<wgpu::BindGroup>,
    status: Option<LiveStatus>,
    /// the renderer failed: the view draws with the raster
    error: Option<String>,
}

/// The live renderers of all views, kept in the callback resources of egui-wgpu.
#[derive(Default)]
struct LiveStore {
    slots: HashMap<u64, Slot>,
    blit: Option<Blit>,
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
    #[allow(clippy::too_many_arguments)]
    pub fn callback(&self, rect: egui::Rect, scene: Arc<RenderScene>, revision: u64, cam: LiveCam, w: u32, h: u32, settings: LiveSettings, interacting: bool) -> egui::PaintCallback {
        egui_wgpu::Callback::new_paint_callback(rect, LiveCb { id: self.id, scene, revision, cam, w, h, settings, interacting })
    }

    /// Status of the renderer and its error, if any.
    pub fn status(&self) -> (Option<LiveStatus>, Option<String>) {
        let Some(g) = gpu() else { return (None, Some("no GPU".into())) };
        let r = g.rs.renderer.read();
        match r.callback_resources.get::<LiveStore>().and_then(|s| s.slots.get(&self.id)) {
            Some(s) => (s.status.clone(), s.error.clone()),
            None => (None, None),
        }
    }

    /// Component (packed pick id) under pixel (x, y) of the last image.
    pub fn pick(&self, x: u32, y: u32) -> Option<u32> {
        let g = gpu()?;
        let r = g.rs.renderer.read();
        r.callback_resources.get::<LiveStore>()?.slots.get(&self.id)?.r.as_ref()?.pick(x, y)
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
    fn prepare(&self, device: &wgpu::Device, queue: &wgpu::Queue, _sd: &egui_wgpu::ScreenDescriptor, enc: &mut wgpu::CommandEncoder, res: &mut egui_wgpu::CallbackResources) -> Vec<wgpu::CommandBuffer> {
        let Some(g) = gpu() else { return vec![] };
        if res.get::<LiveStore>().is_none() {
            res.insert(LiveStore::default());
        }
        let Some(store) = res.get_mut::<LiveStore>() else { return vec![] };
        let LiveStore { slots, blit } = store;
        let blit = blit.get_or_insert_with(|| Blit::new(device, g.rs.target_format));
        let slot = slots.entry(self.id).or_default();
        if slot.error.is_some() {
            slot.bind = None;
            return vec![];
        }
        if slot.r.is_none() {
            match LiveRenderer::new(&g.rs.adapter, device, queue, g.rs.target_format) {
                Ok(r) => slot.r = Some(r),
                Err(e) => {
                    slot.error = Some(e);
                    return vec![];
                }
            }
        }
        let Slot { r, bind, status, error } = slot;
        let Some(r) = r.as_mut() else { return vec![] };
        r.set_scene(&self.scene, self.revision);
        match r.render(enc, &self.cam, self.w.max(1), self.h.max(1), &self.settings, self.interacting) {
            Ok(view) => *bind = Some(blit.bind(device, view)),
            Err(e) => {
                *bind = None;
                *error = Some(e);
            }
        }
        *status = Some(r.status());
        vec![]
    }

    fn paint(&self, _info: egui::PaintCallbackInfo, pass: &mut wgpu::RenderPass<'static>, res: &egui_wgpu::CallbackResources) {
        let Some(store) = res.get::<LiveStore>() else { return };
        let (Some(blit), Some(bind)) = (store.blit.as_ref(), store.slots.get(&self.id).and_then(|s| s.bind.as_ref())) else { return };
        pass.set_pipeline(&blit.pipe);
        pass.set_bind_group(0, bind, &[]);
        pass.draw(0..3, 0..1);
    }
}
