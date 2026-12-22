//! Native `wgpu` GPU compute backend for DFSPH pressure/divergence solves (`omp-render::sph_gpu`).

use omp_core::sph::gpu::{DfsphGpuInput, SphGpuBackend, SphGpuWork};
use std::borrow::Cow;
use std::sync::{Arc, OnceLock, mpsc};

const WG_SIZE: u32 = 256;
const BATCH_ITERS: usize = 4;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuParams {
    nf: u32,
    nb: u32,
    n_wet: u32,
    n_parts: u32,
    min_sup: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    dt: f32,
    dt2: f32,
    rho_tgt: f32,
    inv_rho0: f32,
    omega: f32,
    gx: f32,
    gy: f32,
    gz: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuEdge {
    gx: f32,
    gy: f32,
    gz: f32,
    idx: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuAdamiEdge {
    i: u32,
    wnorm: f32,
}

const WGSL_FLUID: &str = r#"
struct Params {
nf: u32,
nb: u32,
n_wet: u32,
n_parts: u32,
min_sup: u32,
_pad0: u32,
_pad1: u32,
_pad2: u32,
dt: f32,
dt2: f32,
rho_tgt: f32,
inv_rho0: f32,
omega: f32,
gx: f32,
gy: f32,
gz: f32,
};

struct Edge {
gx: f32,
gy: f32,
gz: f32,
idx: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> fnbr_off: array<u32>;
@group(0) @binding(2) var<storage, read> fnbr_edges: array<Edge>;
@group(0) @binding(3) var<storage, read> bnbr_off: array<u32>;
@group(0) @binding(4) var<storage, read> bnbr_edges: array<Edge>;
// p_geom layout (3 * nf vec4s):
//   [0 .. nf)       : sb.xyz, cb
//   [nf .. 2*nf)    : pos.xyz, rho
//   [2*nf .. 3*nf)  : alpha, nn_f32, delta_rho (rho_i - rho_tgt in f64), div_bilat (1.0 if bilateral Drho/Dt, else 0.0)
@group(0) @binding(5) var<storage, read> p_geom: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> vel: array<vec4<f32>>;
// p_dyn layout (nf vec4s): [kappa, dk_over_rho, delta_rho_star_pos_or_drho, err_i]
@group(0) @binding(7) var<storage, read_write> p_dyn: array<vec4<f32>>;
// b_dyn layout (nb vec4s): [b_kappa, b_k_prev, b_dk_over_rho0, 0.0]
@group(0) @binding(8) var<storage, read_write> b_dyn: array<vec4<f32>>;

@compute @workgroup_size(256)
fn df_eval_rho_star(@builtin(global_invocation_id) gid: vec3<u32>) {
let i = gid.x;
if (i >= params.nf) {
    return;
}
let vi = vel[i].xyz;
let sb_cb = p_geom[i];
let delta_rho_i = p_geom[2u * params.nf + i].z;
var sum: f32 = dot(vi, sb_cb.xyz) - sb_cb.w;
let fs = fnbr_off[i];
let fe = fnbr_off[i + 1u];
for (var slot: u32 = fs; slot < fe; slot = slot + 1u) {
    let e = fnbr_edges[slot];
    let vj = vel[e.idx].xyz;
    let dv = vi - vj;
    sum = sum + dv.x * e.gx + dv.y * e.gy + dv.z * e.gz;
}
let ds = delta_rho_i + params.dt * sum;
let ds_pos = max(ds, 0.0);
var d = p_dyn[i];
d.z = ds_pos;
d.w = ds_pos / params.rho_tgt;
p_dyn[i] = d;
}

@compute @workgroup_size(256)
fn df_update_kappa_rho(@builtin(global_invocation_id) gid: vec3<u32>) {
let i = gid.x;
if (i >= params.nf) {
    return;
}
var d = p_dyn[i];
let ds_pos = d.z;
let k_old = d.x;
let rho_i = p_geom[params.nf + i].w;
let alpha_i = p_geom[2u * params.nf + i].x;
var dk: f32 = 0.0;
var k_new: f32 = k_old;
if (ds_pos > 0.0 || k_old > 0.0) {
    let d_raw = params.omega * ds_pos / params.dt2 * alpha_i;
    k_new = max(k_old + d_raw, 0.0);
    dk = k_new - k_old;
}
d.x = k_new;
d.y = dk / rho_i;
p_dyn[i] = d;
}

@compute @workgroup_size(256)
fn df_eval_drho(@builtin(global_invocation_id) gid: vec3<u32>) {
let i = gid.x;
if (i >= params.nf) {
    return;
}
let fs = fnbr_off[i];
let fe = fnbr_off[i + 1u];
let bs = bnbr_off[i];
let be = bnbr_off[i + 1u];
let nn = (fe - fs) + (be - bs);
var d = p_dyn[i];
if (nn < 2u) {
    d.z = 0.0;
    d.w = 0.0;
    p_dyn[i] = d;
    return;
}
let vi = vel[i].xyz;
let sb_cb = p_geom[i];
var s: f32 = dot(vi, sb_cb.xyz) - sb_cb.w;
for (var slot: u32 = fs; slot < fe; slot = slot + 1u) {
    let e = fnbr_edges[slot];
    let vj = vel[e.idx].xyz;
    let dv = vi - vj;
    s = s + dv.x * e.gx + dv.y * e.gy + dv.z * e.gz;
}
var err: f32 = 0.0;
if (p_geom[2u * params.nf + i].w > 0.5) {
    err = abs(s) / params.rho_tgt * params.dt;
} else if (s > 0.0) {
    err = s / params.rho_tgt * params.dt;
}
d.z = s;
d.w = err;
p_dyn[i] = d;
}

@compute @workgroup_size(256)
fn df_update_kappa_v(@builtin(global_invocation_id) gid: vec3<u32>) {
let i = gid.x;
if (i >= params.nf) {
    return;
}
var d = p_dyn[i];
let dr = d.z;
let k_old = d.x;
let rho_i = p_geom[params.nf + i].w;
let g2 = p_geom[2u * params.nf + i];
let alpha_i = g2.x;
let nn = u32(g2.y + 0.5);
var dk: f32 = 0.0;
var k_new: f32 = k_old;
if (nn >= 2u) {
    if (g2.w > 0.5) {
        let d_raw = params.omega * (dr / params.dt) * alpha_i;
        k_new = k_old + d_raw;
        dk = d_raw;
    } else if (dr > 0.0 || k_old > 0.0) {
        let d_raw = params.omega * (dr / params.dt) * alpha_i;
        k_new = max(k_old + d_raw, 0.0);
        dk = k_new - k_old;
    }
}
d.x = k_new;
d.y = dk / rho_i;
p_dyn[i] = d;
}

@compute @workgroup_size(256)
fn df_apply_vel_update(@builtin(global_invocation_id) gid: vec3<u32>) {
let i = gid.x;
if (i >= params.nf) {
    return;
}
let ki = p_dyn[i].y;
var acc = vec3<f32>(0.0, 0.0, 0.0);
let fs = fnbr_off[i];
let fe = fnbr_off[i + 1u];
for (var slot: u32 = fs; slot < fe; slot = slot + 1u) {
    let e = fnbr_edges[slot];
    let c = ki + p_dyn[e.idx].y;
    acc = acc - c * vec3<f32>(e.gx, e.gy, e.gz);
}
let bs = bnbr_off[i];
let be = bnbr_off[i + 1u];
for (var slot: u32 = bs; slot < be; slot = slot + 1u) {
    let e = bnbr_edges[slot];
    let c = ki + b_dyn[e.idx].z;
    acc = acc - c * vec3<f32>(e.gx, e.gy, e.gz);
}
var v = vel[i];
v.x = v.x + params.dt * acc.x;
v.y = v.y + params.dt * acc.y;
v.z = v.z + params.dt * acc.z;
vel[i] = v;
}
"#;

const WGSL_ADAMI: &str = r#"
struct Params {
nf: u32,
nb: u32,
n_wet: u32,
n_parts: u32,
min_sup: u32,
_pad0: u32,
_pad1: u32,
_pad2: u32,
dt: f32,
dt2: f32,
rho_tgt: f32,
inv_rho0: f32,
omega: f32,
gx: f32,
gy: f32,
gz: f32,
};

struct AdamiEdge {
i: u32,
wnorm: f32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> adami_off: array<u32>;
@group(0) @binding(2) var<storage, read> adami_edges: array<AdamiEdge>;
// wet_b_pos[k] = [bp.x, bp.y, bp.z, bitcast<f32>(jb)]
@group(0) @binding(3) var<storage, read> wet_b_pos: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> p_geom: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> p_dyn: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> b_dyn: array<vec4<f32>>;

@compute @workgroup_size(256)
fn df_adami_mirror_hyd(@builtin(global_invocation_id) gid: vec3<u32>) {
let k = gid.x;
if (k >= params.n_wet) {
    return;
}
let wb = wet_b_pos[k];
let bp = wb.xyz;
let jb = bitcast<u32>(wb.w);
let g = vec3<f32>(params.gx, params.gy, params.gz);
let s = adami_off[k];
let e = adami_off[k + 1u];
var acc: f32 = 0.0;
for (var slot: u32 = s; slot < e; slot = slot + 1u) {
    let ae = adami_edges[slot];
    let d = p_dyn[ae.i];
    let ki = d.x;
    let ds_pos = d.z;
    var hyd: f32 = 0.0;
    if (ki > 0.0 || ds_pos > 0.0) {
        let fp = p_geom[params.nf + ae.i].xyz;
        hyd = dot(g, bp - fp);
    }
    acc = acc + ae.wnorm * (ki + hyd);
}
let bk = max(acc, 0.0);
let b_prev = b_dyn[jb].y;
b_dyn[jb] = vec4<f32>(bk, bk, (bk - b_prev) * params.inv_rho0, 0.0);
}

@compute @workgroup_size(256)
fn df_adami_mirror_plain(@builtin(global_invocation_id) gid: vec3<u32>) {
let k = gid.x;
if (k >= params.n_wet) {
    return;
}
let wb = wet_b_pos[k];
let jb = bitcast<u32>(wb.w);
let s = adami_off[k];
let e = adami_off[k + 1u];
var acc: f32 = 0.0;
for (var slot: u32 = s; slot < e; slot = slot + 1u) {
    let ae = adami_edges[slot];
    // p_dyn[i].y = dk / rho_i, p_geom[nf + i].w = rho_i => dk = p_dyn.y * rho_i
    let dk_i = p_dyn[ae.i].y * p_geom[params.nf + ae.i].w;
    acc = acc + ae.wnorm * dk_i;
}
var bd = b_dyn[jb];
bd.x = acc;
bd.z = acc * params.inv_rho0;
b_dyn[jb] = bd;
}
"#;

const WGSL_REDUCE: &str = r#"
struct Params {
nf: u32,
nb: u32,
n_wet: u32,
n_parts: u32,
min_sup: u32,
_pad0: u32,
_pad1: u32,
_pad2: u32,
dt: f32,
dt2: f32,
rho_tgt: f32,
inv_rho0: f32,
omega: f32,
gx: f32,
gy: f32,
gz: f32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> p_dyn: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> partials: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> scalars: array<vec2<f32>>;

var<workgroup> s_sum: array<f32, 256>;
var<workgroup> s_max: array<f32, 256>;

@compute @workgroup_size(256)
fn df_reduce_part(
@builtin(local_invocation_id) lid: vec3<u32>,
@builtin(workgroup_id) wid: vec3<u32>,
) {
let tid = lid.x;
let idx = wid.x * 256u + tid;
var v: f32 = 0.0;
if (idx < params.nf) {
    v = p_dyn[idx].w;
}
s_sum[tid] = v;
s_max[tid] = v;
workgroupBarrier();
var stride: u32 = 128u;
loop {
    if (stride == 0u) {
        break;
    }
    if (tid < stride) {
        s_sum[tid] = s_sum[tid] + s_sum[tid + stride];
        s_max[tid] = max(s_max[tid], s_max[tid + stride]);
    }
    workgroupBarrier();
    stride = stride >> 1u;
}
if (tid == 0u) {
    partials[wid.x] = vec2<f32>(s_sum[0], s_max[0]);
}
}

@compute @workgroup_size(256)
fn df_reduce_fin(@builtin(local_invocation_id) lid: vec3<u32>) {
let tid = lid.x;
var acc_sum: f32 = 0.0;
var acc_max: f32 = 0.0;
var k: u32 = tid;
loop {
    if (k >= params.n_parts) {
        break;
    }
    let p = partials[k];
    acc_sum = acc_sum + p.x;
    acc_max = max(acc_max, p.y);
    k = k + 256u;
}
s_sum[tid] = acc_sum;
s_max[tid] = acc_max;
workgroupBarrier();
var stride: u32 = 128u;
loop {
    if (stride == 0u) {
        break;
    }
    if (tid < stride) {
        s_sum[tid] = s_sum[tid] + s_sum[tid + stride];
        s_max[tid] = max(s_max[tid], s_max[tid + stride]);
    }
    workgroupBarrier();
    stride = stride >> 1u;
}
if (tid == 0u) {
    scalars[0] = vec2<f32>(s_sum[0], s_max[0]);
}
}
"#;

struct SphGpuCtx {
    rd: Arc<crate::device::RenderDevice>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    name: String,
    max_binding: u64,
    bgl_fluid: wgpu::BindGroupLayout,
    bgl_adami: wgpu::BindGroupLayout,
    bgl_reduce: wgpu::BindGroupLayout,
    p_eval_rho_star: wgpu::ComputePipeline,
    p_update_kappa_rho: wgpu::ComputePipeline,
    p_eval_drho: wgpu::ComputePipeline,
    p_update_kappa_v: wgpu::ComputePipeline,
    p_apply_vel_update: wgpu::ComputePipeline,
    p_adami_hyd: wgpu::ComputePipeline,
    p_adami_plain: wgpu::ComputePipeline,
    p_reduce_part: wgpu::ComputePipeline,
    p_reduce_fin: wgpu::ComputePipeline,
}

static SPH_GPU_CTX: OnceLock<Result<Arc<SphGpuCtx>, String>> = OnceLock::new();

fn ctx() -> Result<Arc<SphGpuCtx>, String> {
    SPH_GPU_CTX.get_or_init(|| init_ctx().map(Arc::new)).clone()
}

pub fn available() -> bool {
    ctx().is_ok()
}

pub fn device_name() -> Option<String> {
    ctx().ok().map(|c| c.name.clone())
}

fn init_ctx() -> Result<SphGpuCtx, String> {
    let allow_cpu = std::env::var("OMP_SPH_GPU_ALLOW_CPU_ADAPTER").is_ok_and(|v| v.trim() == "1");
    let rd = crate::device::shared_device_with_software(allow_cpu)
        .map_err(|e| format!("SPH GPU device unavailable: {e}"))?;
    let limits = rd.limits();
    if limits.max_storage_buffers_per_shader_stage < 8 {
        return Err("SPH GPU requires at least 8 storage buffers per shader stage".into());
    }
    let max_binding = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);
    let device = rd.device.clone();
    let queue = rd.queue.clone();
    let name = rd.adapter_info().name.clone();

    let entry = |binding: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    };
    let uni = wgpu::BufferBindingType::Uniform;
    let ro = wgpu::BufferBindingType::Storage { read_only: true };
    let rw = wgpu::BufferBindingType::Storage { read_only: false };

    let bgl_fluid = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("omp-sph-gpu bgl_fluid"),
        entries: &[
            entry(0, uni),
            entry(1, ro),
            entry(2, ro),
            entry(3, ro),
            entry(4, ro),
            entry(5, ro),
            entry(6, rw),
            entry(7, rw),
            entry(8, rw),
        ],
    });
    let bgl_adami = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("omp-sph-gpu bgl_adami"),
        entries: &[entry(0, uni), entry(1, ro), entry(2, ro), entry(3, ro), entry(4, ro), entry(5, ro), entry(6, rw)],
    });
    let bgl_reduce = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("omp-sph-gpu bgl_reduce"),
        entries: &[entry(0, uni), entry(1, ro), entry(2, rw), entry(3, rw)],
    });

    let pl_fluid = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("omp-sph-gpu pl_fluid"),
        bind_group_layouts: &[Some(&bgl_fluid)],
        immediate_size: 0,
    });
    let pl_adami = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("omp-sph-gpu pl_adami"),
        bind_group_layouts: &[Some(&bgl_adami)],
        immediate_size: 0,
    });
    let pl_reduce = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("omp-sph-gpu pl_reduce"),
        bind_group_layouts: &[Some(&bgl_reduce)],
        immediate_size: 0,
    });

    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let internal = device.push_error_scope(wgpu::ErrorFilter::Internal);

    let mod_fluid = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("omp-sph-gpu fluid"),
        source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(WGSL_FLUID)),
    });
    let mod_adami = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("omp-sph-gpu adami"),
        source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(WGSL_ADAMI)),
    });
    let mod_reduce = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("omp-sph-gpu reduce"),
        source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(WGSL_REDUCE)),
    });

    let make_pipe = |layout: &wgpu::PipelineLayout, module: &wgpu::ShaderModule, name: &'static str| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(name),
            layout: Some(layout),
            module,
            entry_point: Some(name),
            compilation_options: Default::default(),
            cache: None,
        })
    };

    let p_eval_rho_star = make_pipe(&pl_fluid, &mod_fluid, "df_eval_rho_star");
    let p_update_kappa_rho = make_pipe(&pl_fluid, &mod_fluid, "df_update_kappa_rho");
    let p_eval_drho = make_pipe(&pl_fluid, &mod_fluid, "df_eval_drho");
    let p_update_kappa_v = make_pipe(&pl_fluid, &mod_fluid, "df_update_kappa_v");
    let p_apply_vel_update = make_pipe(&pl_fluid, &mod_fluid, "df_apply_vel_update");
    let p_adami_hyd = make_pipe(&pl_adami, &mod_adami, "df_adami_mirror_hyd");
    let p_adami_plain = make_pipe(&pl_adami, &mod_adami, "df_adami_mirror_plain");
    let p_reduce_part = make_pipe(&pl_reduce, &mod_reduce, "df_reduce_part");
    let p_reduce_fin = make_pipe(&pl_reduce, &mod_reduce, "df_reduce_fin");

    let e_int = pollster::block_on(internal.pop());
    let e_val = pollster::block_on(validation.pop());
    if let Some(e) = e_val.or(e_int) {
        return Err(format!("SPH WGSL shader validation failed: {e}"));
    }

    Ok(SphGpuCtx {
        rd,
        device,
        queue,
        name,
        max_binding,
        bgl_fluid,
        bgl_adami,
        bgl_reduce,
        p_eval_rho_star,
        p_update_kappa_rho,
        p_eval_drho,
        p_update_kappa_v,
        p_apply_vel_update,
        p_adami_hyd,
        p_adami_plain,
        p_reduce_part,
        p_reduce_fin,
    })
}

impl SphGpuCtx {
    fn check_errors(&self) -> Result<(), String> {
        if let Some(why) = self.rd.lost() {
            return Err(format!("SPH GPU device lost: {why}"));
        }
        let errs = self.rd.take_errors();
        if errs.is_empty() { Ok(()) } else { Err(errs.join("; ")) }
    }

    fn make_buf(&self, label: &str, usage: wgpu::BufferUsages, size: u64) -> Result<wgpu::Buffer, String> {
        let sz = size.max(16).next_multiple_of(4);
        if sz > self.max_binding {
            return Err(format!("SPH GPU buffer '{label}' ({sz} bytes) exceeds limit {}", self.max_binding));
        }
        Ok(self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: sz,
            usage,
            mapped_at_creation: false,
        }))
    }

    fn read_staging(&self, buf: &wgpu::Buffer, bytes: u64) -> Result<Vec<u8>, String> {
        let slice = buf.slice(..bytes);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| format!("SPH GPU poll: {e}"))?;
        rx.recv().map_err(|e| format!("SPH GPU map callback: {e}"))?.map_err(|e| format!("SPH GPU map_async: {e}"))?;
        let out = {
            let view = slice.get_mapped_range().map_err(|e| format!("SPH GPU get_mapped_range: {e}"))?;
            view.to_vec()
        };
        buf.unmap();
        self.check_errors()?;
        Ok(out)
    }
}

/// Persistent reusable GPU buffers and host staging vectors owned by one `SphSolver`.
struct NativeSphGpuWork {
    ctx: Arc<SphGpuCtx>,
    cap_nf: usize,
    cap_nb: usize,
    cap_fnbr: usize,
    cap_bnbr: usize,
    cap_wet: usize,
    cap_adami: usize,
    cap_parts: usize,

    params_buf: wgpu::Buffer,
    fnbr_off_buf: wgpu::Buffer,
    fnbr_edges_buf: wgpu::Buffer,
    bnbr_off_buf: wgpu::Buffer,
    bnbr_edges_buf: wgpu::Buffer,
    p_geom_buf: wgpu::Buffer,
    vel_buf: wgpu::Buffer,
    p_dyn_buf: wgpu::Buffer,
    b_dyn_buf: wgpu::Buffer,
    adami_off_buf: wgpu::Buffer,
    adami_edges_buf: wgpu::Buffer,
    wet_b_pos_buf: wgpu::Buffer,
    _partials_buf: wgpu::Buffer,
    scalars_buf: wgpu::Buffer,

    stage_scalars: wgpu::Buffer,
    stage_vel: wgpu::Buffer,
    stage_p_dyn: wgpu::Buffer,
    stage_b_dyn: wgpu::Buffer,

    bg_fluid: wgpu::BindGroup,
    bg_adami: wgpu::BindGroup,
    bg_reduce: wgpu::BindGroup,

    // Persistent host packing scratch (zero per-substep heap allocations after warmup)
    host_fedges: Vec<GpuEdge>,
    host_bedges: Vec<GpuEdge>,
    host_aedges: Vec<GpuAdamiEdge>,
    host_wet_pos: Vec<[f32; 4]>,
    host_p_geom: Vec<[f32; 4]>,
    host_vel: Vec<[f32; 4]>,
    host_p_dyn: Vec<[f32; 4]>,
    host_b_dyn: Vec<[f32; 4]>,
}

impl NativeSphGpuWork {
    fn allocate(
        ctx: Arc<SphGpuCtx>,
        cap_nf: usize,
        cap_nb: usize,
        cap_fnbr: usize,
        cap_bnbr: usize,
        cap_wet: usize,
        cap_adami: usize,
    ) -> Result<Self, String> {
        let cap_nf = cap_nf.max(1);
        let cap_nb = cap_nb.max(1);
        let cap_fnbr = cap_fnbr.max(1);
        let cap_bnbr = cap_bnbr.max(1);
        let cap_wet = cap_wet.max(1);
        let cap_adami = cap_adami.max(1);
        let cap_parts = ((cap_nf as u32).div_ceil(WG_SIZE) as usize).max(1);

        let ro = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let rw = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        let rd = wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST;

        let params_buf = ctx.make_buf(
            "sph params",
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            std::mem::size_of::<GpuParams>() as u64,
        )?;
        let fnbr_off_buf = ctx.make_buf("sph fnbr_off", ro, ((cap_nf + 1) * 4) as u64)?;
        let fnbr_edges_buf = ctx.make_buf("sph fnbr_edges", ro, (cap_fnbr * std::mem::size_of::<GpuEdge>()) as u64)?;
        let bnbr_off_buf = ctx.make_buf("sph bnbr_off", ro, ((cap_nf + 1) * 4) as u64)?;
        let bnbr_edges_buf = ctx.make_buf("sph bnbr_edges", ro, (cap_bnbr * std::mem::size_of::<GpuEdge>()) as u64)?;
        let p_geom_buf = ctx.make_buf("sph p_geom", ro, (3 * cap_nf * 16) as u64)?;
        let vel_buf = ctx.make_buf("sph vel", rw, (cap_nf * 16) as u64)?;
        let p_dyn_buf = ctx.make_buf("sph p_dyn", rw, (cap_nf * 16) as u64)?;
        let b_dyn_buf = ctx.make_buf("sph b_dyn", rw, (cap_nb * 16) as u64)?;
        let adami_off_buf = ctx.make_buf("sph adami_off", ro, ((cap_wet + 1) * 4) as u64)?;
        let adami_edges_buf =
            ctx.make_buf("sph adami_edges", ro, (cap_adami * std::mem::size_of::<GpuAdamiEdge>()) as u64)?;
        let wet_b_pos_buf = ctx.make_buf("sph wet_b_pos", ro, (cap_wet * 16) as u64)?;
        let partials_buf = ctx.make_buf("sph partials", wgpu::BufferUsages::STORAGE, (cap_parts * 8) as u64)?;
        let scalars_buf = ctx.make_buf("sph scalars", rw, 16)?;

        let stage_scalars = ctx.make_buf("sph stage_scalars", rd, 16)?;
        let stage_vel = ctx.make_buf("sph stage_vel", rd, (cap_nf * 16) as u64)?;
        let stage_p_dyn = ctx.make_buf("sph stage_p_dyn", rd, (cap_nf * 16) as u64)?;
        let stage_b_dyn = ctx.make_buf("sph stage_b_dyn", rd, (cap_nb * 16) as u64)?;

        let bg_fluid = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("omp-sph-gpu bg_fluid"),
            layout: &ctx.bgl_fluid,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: fnbr_off_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: fnbr_edges_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: bnbr_off_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: bnbr_edges_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: p_geom_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: vel_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: p_dyn_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: b_dyn_buf.as_entire_binding() },
            ],
        });
        let bg_adami = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("omp-sph-gpu bg_adami"),
            layout: &ctx.bgl_adami,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: adami_off_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: adami_edges_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: wet_b_pos_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: p_geom_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: p_dyn_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: b_dyn_buf.as_entire_binding() },
            ],
        });
        let bg_reduce = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("omp-sph-gpu bg_reduce"),
            layout: &ctx.bgl_reduce,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: p_dyn_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: partials_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: scalars_buf.as_entire_binding() },
            ],
        });

        ctx.check_errors()?;
        Ok(Self {
            ctx,
            cap_nf,
            cap_nb,
            cap_fnbr,
            cap_bnbr,
            cap_wet,
            cap_adami,
            cap_parts,
            params_buf,
            fnbr_off_buf,
            fnbr_edges_buf,
            bnbr_off_buf,
            bnbr_edges_buf,
            p_geom_buf,
            vel_buf,
            p_dyn_buf,
            b_dyn_buf,
            adami_off_buf,
            adami_edges_buf,
            wet_b_pos_buf,
            _partials_buf: partials_buf,
            scalars_buf,
            stage_scalars,
            stage_vel,
            stage_p_dyn,
            stage_b_dyn,
            bg_fluid,
            bg_adami,
            bg_reduce,
            host_fedges: Vec::new(),
            host_bedges: Vec::new(),
            host_aedges: Vec::new(),
            host_wet_pos: Vec::new(),
            host_p_geom: Vec::new(),
            host_vel: Vec::new(),
            host_p_dyn: Vec::new(),
            host_b_dyn: Vec::new(),
        })
    }

    fn ensure_capacity<'a>(work: &'a mut Option<Self>, inp: &DfsphGpuInput<'_>) -> Result<&'a mut Self, String> {
        let need_nf = inp.nf.max(1);
        let need_nb = inp.nb.max(1);
        let need_fnbr = inp.fnbr_j.len().max(1);
        let need_bnbr = inp.bnbr_jb.len().max(1);
        let need_wet = inp.wet_b_list.len().max(1);
        let need_adami = inp.adami_i.len().max(1);
        let need_parts = ((need_nf as u32).div_ceil(WG_SIZE) as usize).max(1);

        let realloc = work.as_ref().is_none_or(|w| {
            w.cap_nf < need_nf
                || w.cap_nb < need_nb
                || w.cap_fnbr < need_fnbr
                || w.cap_bnbr < need_bnbr
                || w.cap_wet < need_wet
                || w.cap_adami < need_adami
                || w.cap_parts < need_parts
        });
        if realloc {
            let c = ctx()?;
            let grow = |need: usize, cur: usize| need.max(cur.saturating_mul(3) / 2);
            let (cnf, cnb, cfn, cbn, cw, ca) = match work.as_ref() {
                Some(w) => (
                    grow(need_nf, w.cap_nf),
                    grow(need_nb, w.cap_nb),
                    grow(need_fnbr, w.cap_fnbr),
                    grow(need_bnbr, w.cap_bnbr),
                    grow(need_wet, w.cap_wet),
                    grow(need_adami, w.cap_adami),
                ),
                None => (
                    need_nf.next_power_of_two(),
                    need_nb.next_power_of_two(),
                    need_fnbr.next_power_of_two(),
                    need_bnbr.next_power_of_two(),
                    need_wet.next_power_of_two(),
                    need_adami.next_power_of_two(),
                ),
            };
            *work = None;
            *work = Some(Self::allocate(c, cnf, cnb, cfn, cbn, cw, ca)?);
        }
        Ok(work.as_mut().unwrap())
    }

    fn upload_static(&mut self, inp: &DfsphGpuInput<'_>, vel: &[[f64; 3]], omega: f64) -> GpuParams {
        let nf = inp.nf;
        let nb = inp.nb;
        let n_wet = inp.wet_b_list.len();
        let n_parts = (nf as u32).div_ceil(WG_SIZE).max(1);

        let params = GpuParams {
            nf: nf as u32,
            nb: nb as u32,
            n_wet: n_wet as u32,
            n_parts,
            min_sup: inp.min_sup as u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
            dt: inp.dt as f32,
            dt2: (inp.dt * inp.dt) as f32,
            rho_tgt: inp.rho_tgt as f32,
            inv_rho0: inp.inv_rho_ref as f32,
            omega: omega as f32,
            gx: inp.gravity[0] as f32,
            gy: inp.gravity[1] as f32,
            gz: inp.gravity[2] as f32,
        };
        self.ctx.queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));
        self.ctx.queue.write_buffer(&self.fnbr_off_buf, 0, bytemuck::cast_slice(inp.fnbr_off));
        self.ctx.queue.write_buffer(&self.bnbr_off_buf, 0, bytemuck::cast_slice(inp.bnbr_off));

        self.host_fedges.clear();
        self.host_fedges.reserve(inp.fnbr_j.len());
        for s in 0..inp.fnbr_j.len() {
            self.host_fedges.push(GpuEdge {
                gx: inp.fnbr_mgw_x[s],
                gy: inp.fnbr_mgw_y[s],
                gz: inp.fnbr_mgw_z[s],
                idx: inp.fnbr_j[s],
            });
        }
        if !self.host_fedges.is_empty() {
            self.ctx.queue.write_buffer(&self.fnbr_edges_buf, 0, bytemuck::cast_slice(&self.host_fedges));
        }

        self.host_bedges.clear();
        self.host_bedges.reserve(inp.bnbr_jb.len());
        for s in 0..inp.bnbr_jb.len() {
            self.host_bedges.push(GpuEdge {
                gx: inp.bnbr_pgw_x[s],
                gy: inp.bnbr_pgw_y[s],
                gz: inp.bnbr_pgw_z[s],
                idx: inp.bnbr_jb[s],
            });
        }
        if !self.host_bedges.is_empty() {
            self.ctx.queue.write_buffer(&self.bnbr_edges_buf, 0, bytemuck::cast_slice(&self.host_bedges));
        }

        if n_wet > 0 {
            self.ctx.queue.write_buffer(&self.adami_off_buf, 0, bytemuck::cast_slice(inp.adami_off));
            self.host_aedges.clear();
            self.host_aedges.reserve(inp.adami_i.len());
            for s in 0..inp.adami_i.len() {
                self.host_aedges.push(GpuAdamiEdge { i: inp.adami_i[s], wnorm: inp.adami_wnorm[s] });
            }
            if !self.host_aedges.is_empty() {
                self.ctx.queue.write_buffer(&self.adami_edges_buf, 0, bytemuck::cast_slice(&self.host_aedges));
            }
            self.host_wet_pos.clear();
            self.host_wet_pos.reserve(n_wet);
            for &jb in inp.wet_b_list {
                let bp = inp.b_pos[jb as usize];
                self.host_wet_pos.push([bp[0] as f32, bp[1] as f32, bp[2] as f32, f32::from_bits(jb)]);
            }
            self.ctx.queue.write_buffer(&self.wet_b_pos_buf, 0, bytemuck::cast_slice(&self.host_wet_pos));
        }

        self.host_p_geom.resize(3 * nf, [0.0; 4]);
        for i in 0..nf {
            let sb = inp.sb_vec[i];
            let p = inp.pos[i];
            let nn = (inp.fnbr_off[i + 1] - inp.fnbr_off[i]) + (inp.bnbr_off[i + 1] - inp.bnbr_off[i]);
            let delta_rho = (inp.rho[i] - inp.rho_tgt) as f32;
            self.host_p_geom[i] = [sb[0] as f32, sb[1] as f32, sb[2] as f32, inp.cb_val[i] as f32];
            self.host_p_geom[nf + i] = [p[0] as f32, p[1] as f32, p[2] as f32, inp.rho[i] as f32];
            let n_in = inp.normal_in.get(i).copied().unwrap_or([0.0; 3]);
            let div_bilat = if omp_core::sph::solver::is_div_bilateral(
                nn as usize,
                inp.rho[i],
                inp.rho_tgt,
                inp.min_sup,
                inp.has_st,
                n_in,
                inp.h,
            ) {
                1.0_f32
            } else {
                0.0_f32
            };
            self.host_p_geom[2 * nf + i] = [inp.alpha[i] as f32, nn as f32, delta_rho, div_bilat];
        }
        self.ctx.queue.write_buffer(&self.p_geom_buf, 0, bytemuck::cast_slice(&self.host_p_geom));

        self.host_vel.clear();
        self.host_vel.reserve(nf);
        for v in vel {
            self.host_vel.push([v[0] as f32, v[1] as f32, v[2] as f32, 0.0]);
        }
        self.ctx.queue.write_buffer(&self.vel_buf, 0, bytemuck::cast_slice(&self.host_vel));

        self.host_p_dyn.resize(nf, [0.0; 4]);
        self.host_p_dyn.fill([0.0; 4]);
        self.ctx.queue.write_buffer(&self.p_dyn_buf, 0, bytemuck::cast_slice(&self.host_p_dyn));

        if nb > 0 {
            self.host_b_dyn.resize(nb, [0.0; 4]);
            self.host_b_dyn.fill([0.0; 4]);
            self.ctx.queue.write_buffer(&self.b_dyn_buf, 0, bytemuck::cast_slice(&self.host_b_dyn));
        }

        params
    }

    fn read_err_scalars(&self, nf: usize) -> Result<(f64, f64), String> {
        let raw = self.ctx.read_staging(&self.stage_scalars, 8)?;
        let sum_e = f32::from_ne_bytes(raw[0..4].try_into().unwrap()) as f64;
        let max_e = f32::from_ne_bytes(raw[4..8].try_into().unwrap()) as f64;
        if !sum_e.is_finite() || !max_e.is_finite() {
            return Err("SPH GPU non-finite error scalar".into());
        }
        Ok((sum_e / (nf.max(1) as f64), max_e))
    }
}

/// Runs the DFSPH constant-density pressure loop on the GPU and writes converged `vel`, `kr`,
/// and wet `b_kappa` back to the host arrays. On any GPU error or non-finite value, leaves host
/// arrays untouched and returns `Err` for seamless CPU fallback.
fn solve_dfsph_density_gpu_native(
    work: &mut Option<NativeSphGpuWork>,
    inp: &DfsphGpuInput<'_>,
    vel: &mut [[f64; 3]],
    kr: &mut [f64],
    b_kappa: &mut [f64],
) -> Result<(), String> {
    let nf = inp.nf;
    if nf == 0 {
        return Ok(());
    }
    let w = NativeSphGpuWork::ensure_capacity(work, inp)?;
    let mut omega = 0.50_f64;
    let mut params = w.upload_static(inp, vel, omega);
    let wg_f = (nf as u32).div_ceil(WG_SIZE);
    let wg_wet = (inp.wet_b_list.len() as u32).div_ceil(WG_SIZE);

    // Initial rho_star + reduction
    {
        let mut enc =
            w.ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("sph dfsph init") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sph dfsph init pass"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, &w.bg_fluid, &[]);
            pass.set_pipeline(&w.ctx.p_eval_rho_star);
            pass.dispatch_workgroups(wg_f, 1, 1);

            pass.set_bind_group(0, &w.bg_reduce, &[]);
            pass.set_pipeline(&w.ctx.p_reduce_part);
            pass.dispatch_workgroups(wg_f, 1, 1);
            pass.set_pipeline(&w.ctx.p_reduce_fin);
            pass.dispatch_workgroups(1, 1, 1);
        }
        enc.copy_buffer_to_buffer(&w.scalars_buf, 0, &w.stage_scalars, 0, 8);
        w.ctx.queue.submit(std::iter::once(enc.finish()));
    }
    let (mut avg_e, mut max_e) = w.read_err_scalars(nf)?;
    if (avg_e >= inp.tol || max_e >= inp.max_guard) && inp.warm_scale > 0.0 && kr.len() >= nf {
        let sc = inp.warm_scale;
        let mut any_warm = false;
        w.host_p_dyn.resize(nf, [0.0; 4]);
        for i in 0..nf {
            let kw = kr[i] * sc;
            if kw.is_finite() && kw > 0.0 {
                let rho_i = inp.rho[i].max(1e-12);
                w.host_p_dyn[i] = [kw as f32, (kw / rho_i) as f32, 0.0, 0.0];
                any_warm = true;
            } else {
                w.host_p_dyn[i] = [0.0; 4];
            }
        }
        if any_warm {
            w.ctx.queue.write_buffer(&w.p_dyn_buf, 0, bytemuck::cast_slice(&w.host_p_dyn));
            let mut enc = w
                .ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("sph dfsph density warmstart") });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("sph dfsph density warmstart pass"),
                    timestamp_writes: None,
                });
                // Populate p_dyn.z (delta_rho_star_pos_cold) while preserving warm p_dyn.x / p_dyn.y
                pass.set_bind_group(0, &w.bg_fluid, &[]);
                pass.set_pipeline(&w.ctx.p_eval_rho_star);
                pass.dispatch_workgroups(wg_f, 1, 1);

                if wg_wet > 0 {
                    pass.set_bind_group(0, &w.bg_adami, &[]);
                    pass.set_pipeline(&w.ctx.p_adami_hyd);
                    pass.dispatch_workgroups(wg_wet, 1, 1);
                }

                pass.set_bind_group(0, &w.bg_fluid, &[]);
                pass.set_pipeline(&w.ctx.p_apply_vel_update);
                pass.dispatch_workgroups(wg_f, 1, 1);

                pass.set_pipeline(&w.ctx.p_eval_rho_star);
                pass.dispatch_workgroups(wg_f, 1, 1);

                pass.set_bind_group(0, &w.bg_reduce, &[]);
                pass.set_pipeline(&w.ctx.p_reduce_part);
                pass.dispatch_workgroups(wg_f, 1, 1);
                pass.set_pipeline(&w.ctx.p_reduce_fin);
                pass.dispatch_workgroups(1, 1, 1);
            }
            enc.copy_buffer_to_buffer(&w.scalars_buf, 0, &w.stage_scalars, 0, 8);
            w.ctx.queue.submit(std::iter::once(enc.finish()));

            if let Ok((avg_w, max_w)) = w.read_err_scalars(nf)
                && avg_w < avg_e
            {
                avg_e = avg_w;
                max_e = max_w;
            } else {
                w.ctx.queue.write_buffer(&w.vel_buf, 0, bytemuck::cast_slice(&w.host_vel));
                w.host_p_dyn.fill([0.0; 4]);
                w.ctx.queue.write_buffer(&w.p_dyn_buf, 0, bytemuck::cast_slice(&w.host_p_dyn));
                if inp.nb > 0 {
                    w.host_b_dyn.fill([0.0; 4]);
                    w.ctx.queue.write_buffer(&w.b_dyn_buf, 0, bytemuck::cast_slice(&w.host_b_dyn));
                }
                let mut enc = w.ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("sph dfsph density cold restore"),
                });
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("sph dfsph density cold restore pass"),
                        timestamp_writes: None,
                    });
                    pass.set_bind_group(0, &w.bg_fluid, &[]);
                    pass.set_pipeline(&w.ctx.p_eval_rho_star);
                    pass.dispatch_workgroups(wg_f, 1, 1);
                }
                w.ctx.queue.submit(std::iter::once(enc.finish()));
            }
        }
    }
    let mut prev_max_e = max_e;
    let mut it = 0usize;

    while it < inp.max_iters {
        if avg_e < inp.tol
            && (max_e < inp.max_guard || (it >= 12 && avg_e < 0.5 * inp.tol && max_e > 0.98 * prev_max_e))
        {
            break;
        }
        let batch = (inp.max_iters - it).min(BATCH_ITERS);
        let mut enc = w
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("sph dfsph density batch") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sph dfsph density pass"),
                timestamp_writes: None,
            });
            for _ in 0..batch {
                pass.set_bind_group(0, &w.bg_fluid, &[]);
                pass.set_pipeline(&w.ctx.p_update_kappa_rho);
                pass.dispatch_workgroups(wg_f, 1, 1);

                if wg_wet > 0 {
                    pass.set_bind_group(0, &w.bg_adami, &[]);
                    pass.set_pipeline(&w.ctx.p_adami_hyd);
                    pass.dispatch_workgroups(wg_wet, 1, 1);
                }

                pass.set_bind_group(0, &w.bg_fluid, &[]);
                pass.set_pipeline(&w.ctx.p_apply_vel_update);
                pass.dispatch_workgroups(wg_f, 1, 1);

                pass.set_pipeline(&w.ctx.p_eval_rho_star);
                pass.dispatch_workgroups(wg_f, 1, 1);
            }
            pass.set_bind_group(0, &w.bg_reduce, &[]);
            pass.set_pipeline(&w.ctx.p_reduce_part);
            pass.dispatch_workgroups(wg_f, 1, 1);
            pass.set_pipeline(&w.ctx.p_reduce_fin);
            pass.dispatch_workgroups(1, 1, 1);
        }
        enc.copy_buffer_to_buffer(&w.scalars_buf, 0, &w.stage_scalars, 0, 8);
        w.ctx.queue.submit(std::iter::once(enc.finish()));

        let (ae, me) = w.read_err_scalars(nf)?;
        if ae > avg_e * 1.02 && omega > 0.45 {
            omega = 0.45;
            params.omega = omega as f32;
            w.ctx.queue.write_buffer(&w.params_buf, 0, bytemuck::bytes_of(&params));
        }
        prev_max_e = max_e;
        avg_e = ae;
        max_e = me;
        it += batch;
    }

    // Download converged vel, p_dyn (kappa), and b_dyn (b_kappa) in one command submission
    let vel_bytes = (nf * 16) as u64;
    let bd_bytes = (inp.nb.max(1) * 16) as u64;
    {
        let mut enc =
            w.ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("sph dfsph readback") });
        enc.copy_buffer_to_buffer(&w.vel_buf, 0, &w.stage_vel, 0, vel_bytes);
        enc.copy_buffer_to_buffer(&w.p_dyn_buf, 0, &w.stage_p_dyn, 0, vel_bytes);
        if inp.nb > 0 && !inp.wet_b_list.is_empty() {
            enc.copy_buffer_to_buffer(&w.b_dyn_buf, 0, &w.stage_b_dyn, 0, bd_bytes);
        }
        w.ctx.queue.submit(std::iter::once(enc.finish()));
    }
    #[inline]
    fn read_vec4(raw: &[u8], idx: usize) -> [f32; 4] {
        let b = idx * 16;
        [
            f32::from_ne_bytes(raw[b..b + 4].try_into().unwrap()),
            f32::from_ne_bytes(raw[b + 4..b + 8].try_into().unwrap()),
            f32::from_ne_bytes(raw[b + 8..b + 12].try_into().unwrap()),
            f32::from_ne_bytes(raw[b + 12..b + 16].try_into().unwrap()),
        ]
    }

    let vel_raw = w.ctx.read_staging(&w.stage_vel, vel_bytes)?;
    let pd_raw = w.ctx.read_staging(&w.stage_p_dyn, vel_bytes)?;
    let bd_raw = if inp.nb > 0 && !inp.wet_b_list.is_empty() {
        Some(w.ctx.read_staging(&w.stage_b_dyn, bd_bytes)?)
    } else {
        None
    };

    // Validate finiteness before mutating CPU state
    for i in 0..nf {
        let v = read_vec4(&vel_raw, i);
        let p = read_vec4(&pd_raw, i);
        if !v[0].is_finite() || !v[1].is_finite() || !v[2].is_finite() || !p[0].is_finite() {
            return Err("SPH GPU density solve produced non-finite value".into());
        }
    }
    if let Some(bdr) = bd_raw.as_deref() {
        for &jb_u32 in inp.wet_b_list {
            let bk = read_vec4(bdr, jb_u32 as usize)[0];
            if !bk.is_finite() {
                return Err("SPH GPU boundary kappa non-finite".into());
            }
        }
        for &jb_u32 in inp.wet_b_list {
            let jb = jb_u32 as usize;
            b_kappa[jb] = read_vec4(bdr, jb)[0] as f64;
        }
    }
    for i in 0..nf {
        let v = read_vec4(&vel_raw, i);
        let p = read_vec4(&pd_raw, i);
        vel[i] = [v[0] as f64, v[1] as f64, v[2] as f64];
        kr[i] = p[0] as f64;
    }
    Ok(())
}

/// Runs the DFSPH divergence-free velocity loop on the GPU and writes converged `vel` and `kv`
/// back to host arrays. Leaves host arrays untouched on any error for seamless CPU fallback.
fn solve_dfsph_divergence_gpu_native(
    work: &mut Option<NativeSphGpuWork>,
    inp: &DfsphGpuInput<'_>,
    vel: &mut [[f64; 3]],
    kv: &mut [f64],
) -> Result<(), String> {
    let nf = inp.nf;
    if nf == 0 {
        return Ok(());
    }
    let w = NativeSphGpuWork::ensure_capacity(work, inp)?;
    let mut omega = 0.50_f64;
    let mut params = w.upload_static(inp, vel, omega);
    let wg_f = (nf as u32).div_ceil(WG_SIZE);
    let wg_wet = (inp.wet_b_list.len() as u32).div_ceil(WG_SIZE);

    {
        let mut enc =
            w.ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("sph dfsph div init") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sph dfsph div init pass"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, &w.bg_fluid, &[]);
            pass.set_pipeline(&w.ctx.p_eval_drho);
            pass.dispatch_workgroups(wg_f, 1, 1);

            pass.set_bind_group(0, &w.bg_reduce, &[]);
            pass.set_pipeline(&w.ctx.p_reduce_part);
            pass.dispatch_workgroups(wg_f, 1, 1);
            pass.set_pipeline(&w.ctx.p_reduce_fin);
            pass.dispatch_workgroups(1, 1, 1);
        }
        enc.copy_buffer_to_buffer(&w.scalars_buf, 0, &w.stage_scalars, 0, 8);
        w.ctx.queue.submit(std::iter::once(enc.finish()));
    }
    let (mut davg, mut dmax) = w.read_err_scalars(nf)?;
    if (davg >= inp.tol || dmax >= inp.max_guard) && inp.warm_scale > 0.0 && kv.len() >= nf {
        let sc = inp.warm_scale;
        let mut any_warm = false;
        w.host_p_dyn.resize(nf, [0.0; 4]);
        for i in 0..nf {
            let nn = (inp.fnbr_off[i + 1] - inp.fnbr_off[i]) + (inp.bnbr_off[i + 1] - inp.bnbr_off[i]);
            let kw = kv[i] * sc;
            if nn >= 2 && kw.is_finite() && kw > 0.0 {
                let rho_i = inp.rho[i].max(1e-12);
                w.host_p_dyn[i] = [kw as f32, (kw / rho_i) as f32, 0.0, 0.0];
                any_warm = true;
            } else {
                w.host_p_dyn[i] = [0.0; 4];
            }
        }
        if any_warm {
            w.ctx.queue.write_buffer(&w.p_dyn_buf, 0, bytemuck::cast_slice(&w.host_p_dyn));
            let mut enc = w
                .ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("sph dfsph div warmstart") });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("sph dfsph div warmstart pass"),
                    timestamp_writes: None,
                });
                if wg_wet > 0 {
                    pass.set_bind_group(0, &w.bg_adami, &[]);
                    pass.set_pipeline(&w.ctx.p_adami_plain);
                    pass.dispatch_workgroups(wg_wet, 1, 1);
                }
                pass.set_bind_group(0, &w.bg_fluid, &[]);
                pass.set_pipeline(&w.ctx.p_apply_vel_update);
                pass.dispatch_workgroups(wg_f, 1, 1);

                pass.set_pipeline(&w.ctx.p_eval_drho);
                pass.dispatch_workgroups(wg_f, 1, 1);

                pass.set_bind_group(0, &w.bg_reduce, &[]);
                pass.set_pipeline(&w.ctx.p_reduce_part);
                pass.dispatch_workgroups(wg_f, 1, 1);
                pass.set_pipeline(&w.ctx.p_reduce_fin);
                pass.dispatch_workgroups(1, 1, 1);
            }
            enc.copy_buffer_to_buffer(&w.scalars_buf, 0, &w.stage_scalars, 0, 8);
            w.ctx.queue.submit(std::iter::once(enc.finish()));

            if let Ok((da_w, dm_w)) = w.read_err_scalars(nf)
                && da_w < davg
            {
                davg = da_w;
                dmax = dm_w;
            } else {
                w.ctx.queue.write_buffer(&w.vel_buf, 0, bytemuck::cast_slice(&w.host_vel));
                w.host_p_dyn.fill([0.0; 4]);
                w.ctx.queue.write_buffer(&w.p_dyn_buf, 0, bytemuck::cast_slice(&w.host_p_dyn));
                if inp.nb > 0 {
                    w.host_b_dyn.fill([0.0; 4]);
                    w.ctx.queue.write_buffer(&w.b_dyn_buf, 0, bytemuck::cast_slice(&w.host_b_dyn));
                }
                let mut enc = w.ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("sph dfsph div cold restore"),
                });
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("sph dfsph div cold restore pass"),
                        timestamp_writes: None,
                    });
                    pass.set_bind_group(0, &w.bg_fluid, &[]);
                    pass.set_pipeline(&w.ctx.p_eval_drho);
                    pass.dispatch_workgroups(wg_f, 1, 1);
                }
                w.ctx.queue.submit(std::iter::once(enc.finish()));
            }
        }
    }
    let mut prev_dmax = dmax;
    let mut it = 0usize;

    while it < inp.max_iters {
        if davg < inp.tol && (dmax < inp.max_guard || (it >= 10 && davg < 0.5 * inp.tol && dmax > 0.98 * prev_dmax)) {
            break;
        }
        let batch = (inp.max_iters - it).min(BATCH_ITERS);
        let mut enc =
            w.ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("sph dfsph div batch") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sph dfsph div pass"),
                timestamp_writes: None,
            });
            for _ in 0..batch {
                pass.set_bind_group(0, &w.bg_fluid, &[]);
                pass.set_pipeline(&w.ctx.p_update_kappa_v);
                pass.dispatch_workgroups(wg_f, 1, 1);

                if wg_wet > 0 {
                    pass.set_bind_group(0, &w.bg_adami, &[]);
                    pass.set_pipeline(&w.ctx.p_adami_plain);
                    pass.dispatch_workgroups(wg_wet, 1, 1);
                }

                pass.set_bind_group(0, &w.bg_fluid, &[]);
                pass.set_pipeline(&w.ctx.p_apply_vel_update);
                pass.dispatch_workgroups(wg_f, 1, 1);

                pass.set_pipeline(&w.ctx.p_eval_drho);
                pass.dispatch_workgroups(wg_f, 1, 1);
            }
            pass.set_bind_group(0, &w.bg_reduce, &[]);
            pass.set_pipeline(&w.ctx.p_reduce_part);
            pass.dispatch_workgroups(wg_f, 1, 1);
            pass.set_pipeline(&w.ctx.p_reduce_fin);
            pass.dispatch_workgroups(1, 1, 1);
        }
        enc.copy_buffer_to_buffer(&w.scalars_buf, 0, &w.stage_scalars, 0, 8);
        w.ctx.queue.submit(std::iter::once(enc.finish()));

        let (da, dm) = w.read_err_scalars(nf)?;
        if da > davg * 1.02 && omega > 0.45 {
            omega = 0.45;
            params.omega = omega as f32;
            w.ctx.queue.write_buffer(&w.params_buf, 0, bytemuck::bytes_of(&params));
        }
        prev_dmax = dmax;
        davg = da;
        dmax = dm;
        it += batch;
    }

    let vel_bytes = (nf * 16) as u64;
    {
        let mut enc = w
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("sph dfsph div readback") });
        enc.copy_buffer_to_buffer(&w.vel_buf, 0, &w.stage_vel, 0, vel_bytes);
        enc.copy_buffer_to_buffer(&w.p_dyn_buf, 0, &w.stage_p_dyn, 0, vel_bytes);
        w.ctx.queue.submit(std::iter::once(enc.finish()));
    }
    #[inline]
    fn read_vec4(raw: &[u8], idx: usize) -> [f32; 4] {
        let b = idx * 16;
        [
            f32::from_ne_bytes(raw[b..b + 4].try_into().unwrap()),
            f32::from_ne_bytes(raw[b + 4..b + 8].try_into().unwrap()),
            f32::from_ne_bytes(raw[b + 8..b + 12].try_into().unwrap()),
            f32::from_ne_bytes(raw[b + 12..b + 16].try_into().unwrap()),
        ]
    }

    let vel_raw = w.ctx.read_staging(&w.stage_vel, vel_bytes)?;
    let pd_raw = w.ctx.read_staging(&w.stage_p_dyn, vel_bytes)?;

    for i in 0..nf {
        let v = read_vec4(&vel_raw, i);
        let p = read_vec4(&pd_raw, i);
        if !v[0].is_finite() || !v[1].is_finite() || !v[2].is_finite() || !p[0].is_finite() {
            return Err("SPH GPU divergence solve produced non-finite value".into());
        }
    }
    for i in 0..nf {
        let v = read_vec4(&vel_raw, i);
        let p = read_vec4(&pd_raw, i);
        vel[i] = [v[0] as f64, v[1] as f64, v[2] as f64];
        kv[i] = p[0] as f64;
    }
    Ok(())
}

pub fn solve_dfsph_density_gpu(
    work: &mut Option<SphGpuWork>,
    inp: &DfsphGpuInput<'_>,
    vel: &mut [[f64; 3]],
    kr: &mut [f64],
    b_kappa: &mut [f64],
) -> Result<(), String> {
    let mut native_opt = work.take().and_then(|w| w.downcast::<NativeSphGpuWork>().ok());
    let res = solve_dfsph_density_gpu_native(&mut native_opt, inp, vel, kr, b_kappa);
    if let Some(nw) = native_opt {
        *work = Some(SphGpuWork::new(nw));
    }
    res
}

pub fn solve_dfsph_divergence_gpu(
    work: &mut Option<SphGpuWork>,
    inp: &DfsphGpuInput<'_>,
    vel: &mut [[f64; 3]],
    kv: &mut [f64],
) -> Result<(), String> {
    let mut native_opt = work.take().and_then(|w| w.downcast::<NativeSphGpuWork>().ok());
    let res = solve_dfsph_divergence_gpu_native(&mut native_opt, inp, vel, kv);
    if let Some(nw) = native_opt {
        *work = Some(SphGpuWork::new(nw));
    }
    res
}

pub fn register() {
    omp_core::sph::gpu::register_backend(SphGpuBackend {
        available,
        device_name,
        solve_density: solve_dfsph_density_gpu,
        solve_divergence: solve_dfsph_divergence_gpu,
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn div_bilateral_flag_matches_cpu_predicate_on_capillary_surface() {
        let rho_tgt = 1000.0_f64;
        let h = 0.05_f64;
        let min_sup = 8usize;
        // Particle 0: deep interior (full support, rho >= 0.995 * rho_tgt, small |normal_in|*h)
        // Particle 1: capillary free surface (rho >= 0.995 * rho_tgt, large |normal_in|*h >= 0.02)
        // Particle 2: slightly under-dense shell (rho = 0.98 * rho_tgt >= 0.95 but < 0.995)
        let nf = 3usize;
        let rho = [1000.0, 1000.0, 980.0];
        let normal_in = [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let fnbr_off = [0u32, 8, 16, 24];
        let bnbr_off = [0u32, 0, 0, 0];
        let fnbr_j = vec![0u32; 24];
        let fg = vec![0.0_f32; 24];
        let sb_vec = vec![[0.0; 3]; nf];
        let cb_val = vec![0.0; nf];
        let pos = vec![[0.0; 3]; nf];
        let alpha = vec![1.0; nf];

        let mk = |has_st: bool| DfsphGpuInput {
            nf,
            nb: 0,
            fnbr_off: &fnbr_off,
            fnbr_j: &fnbr_j,
            fnbr_mgw_x: &fg,
            fnbr_mgw_y: &fg,
            fnbr_mgw_z: &fg,
            bnbr_off: &bnbr_off,
            bnbr_jb: &[],
            bnbr_pgw_x: &[],
            bnbr_pgw_y: &[],
            bnbr_pgw_z: &[],
            wet_b_list: &[],
            adami_off: &[],
            adami_i: &[],
            adami_wnorm: &[],
            sb_vec: &sb_vec,
            cb_val: &cb_val,
            pos: &pos,
            b_pos: &[],
            rho: &rho,
            alpha: &alpha,
            normal_in: &normal_in,
            has_st,
            h,
            gravity: [0.0; 3],
            rho_tgt,
            inv_rho_ref: 1.0 / rho_tgt,
            dt: 1e-3,
            warm_scale: 0.0,
            tol: 1e-4,
            max_guard: 1e-2,
            min_sup,
            max_iters: 10,
        };

        // With surface tension enabled: only particle 0 is bilateral; 1 and 2 stay unilateral.
        let inp_st = mk(true);
        assert!(omp_core::sph::solver::is_div_bilateral(8, rho[0], rho_tgt, min_sup, true, normal_in[0], h));
        assert!(!omp_core::sph::solver::is_div_bilateral(8, rho[1], rho_tgt, min_sup, true, normal_in[1], h));
        assert!(!omp_core::sph::solver::is_div_bilateral(8, rho[2], rho_tgt, min_sup, true, normal_in[2], h));
        // Without surface tension: all three qualify under the 0.95 * rho_tgt threshold.
        assert!(omp_core::sph::solver::is_div_bilateral(8, rho[1], rho_tgt, min_sup, false, normal_in[1], h));
        assert!(omp_core::sph::solver::is_div_bilateral(8, rho[2], rho_tgt, min_sup, false, normal_in[2], h));

        // Also check GPU shader compilation & upload/divergence parity when an adapter is available.
        let mut nw = None;
        let mut vel = [[0.0; 3]; 3];
        let mut kv = [0.0; 3];
        if available() {
            solve_dfsph_divergence_gpu_native(&mut nw, &inp_st, &mut vel, &mut kv)
                .expect("GPU divergence solve with surface tension guard");
            if let Some(nw) = nw.as_ref() {
                assert_eq!(nw.host_p_geom[2 * nf][3], 1.0);
                assert_eq!(nw.host_p_geom[2 * nf + 1][3], 0.0);
                assert_eq!(nw.host_p_geom[2 * nf + 2][3], 0.0);
            }
        }
    }
}
