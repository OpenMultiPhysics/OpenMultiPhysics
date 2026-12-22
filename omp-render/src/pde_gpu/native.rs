//! wgpu implementation: device context, [`GpuCsr`] (a CSR matrix resident on the GPU) and the GPU-resident CG /
//! BiCGStab solvers. Native targets only.

use std::any::Any;
use std::borrow::Cow;
use std::hash::{Hash, Hasher};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use super::shaders::{self, *};
use omp_core::pde::gpu::{
    Device, GpuError, GpuInfo, GpuKrylov, Precision, auto_min_nnz, disabled_by_env, resolve_precision, wants_gpu,
};
use omp_core::pde::krylov::{LinearOperator, SolveStats, SolverOptions, StopReason};
use omp_core::pde::sparse::{CsrMatrix, Scalar, norm2};

/// Relative residual reduction asked from one single-precision inner solve of the refinement loop. Looser than
/// the attainable `~ eps_f32 * cond(A)` for moderately conditioned systems, so each pass reliably gains digits.
const F32_INNER_RTOL: f64 = 1e-4;
/// A single-precision refinement pass must cut the true residual by at least this factor, else the refinement has
/// stagnated (the matrix is too ill-conditioned for `f32` kernels).
const F32_MIN_PROGRESS: f64 = 0.5;
const F32_MAX_OUTER: usize = 30;
const F32_NO_F64_MAX_OUTER: usize = 8;
const F32_NO_F64_STALL_PROGRESS: f64 = 0.25;
const F64_MAX_OUTER: usize = 5;
/// Iterations without a new best recurrence residual after which an inner solve gives up (at least; see
/// [`stall_window`]).
const STALL_ITERS: usize = 100;

/// Stall window of an inner solve with `n` unknowns. A Krylov iteration advances the information one stencil layer
/// per product, so for transport-dominated operators the residual of BiCGStab can stay flat (or oscillate) until the
/// Krylov space spans the domain, about the grid diameter `~ sqrt(n)` products across in 2D (twice that to cross both
/// ways); a fixed window then cuts off a solve that is about to converge.
fn stall_window(n: usize) -> usize {
    STALL_ITERS.max(2 * (n as f64).sqrt().ceil() as usize)
}

// =====================================================================================================================
// Device context
// =====================================================================================================================

/// Maximum number of `GpuCsr` instances retained in the context-level pattern cache for `try_solve`.
const GPU_CSR_CACHE_CAP: usize = 4;

#[derive(Clone, Copy, PartialEq, Eq)]
struct PatternKey {
    n: usize,
    nnz: usize,
    prec: Precision,
    hash: u64,
}

impl PatternKey {
    fn of(a: &CsrMatrix<f64>, prec: Precision) -> Self {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        a.row_ptr().hash(&mut h);
        a.col_idx().hash(&mut h);
        Self { n: a.nrows(), nnz: a.nnz(), prec, hash: h.finish() }
    }
}

struct CachedEntry {
    key: PatternKey,
    row_ptr: Vec<usize>,
    col_idx: Vec<usize>,
    gpu: GpuCsr,
}

struct Ctx {
    rd: Arc<crate::device::RenderDevice>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    info: GpuInfo,
    limits: wgpu::Limits,
    bgl: wgpu::BindGroupLayout,
    layout: wgpu::PipelineLayout,
    /// Pipelines per precision (`[f32, f64]`), compiled on first use.
    pipes: [OnceLock<Result<Vec<wgpu::ComputePipeline>, String>>; 2],
    /// Bounded LRU cache of uploaded sparsity patterns + work buffers for repeated `try_solve` calls.
    cache: Mutex<Vec<CachedEntry>>,
}

static CTX: OnceLock<Result<Arc<Ctx>, GpuError>> = OnceLock::new();

fn context() -> Result<Arc<Ctx>, GpuError> {
    CTX.get_or_init(|| init().map(Arc::new)).clone()
}

fn init() -> Result<Ctx, GpuError> {
    if disabled_by_env() {
        return Err(GpuError::Disabled);
    }
    // A software rasterizer (lavapipe, WARP) is slower than the CPU solvers; allow it only on request (CI runs of the
    // GPU code path).
    let allow_cpu = std::env::var("OMP_PDE_GPU_ALLOW_CPU_ADAPTER").is_ok_and(|v| v.trim() == "1");
    let rd = crate::device::shared_device_with_software(allow_cpu).map_err(|e| match e {
        crate::device::RenderDeviceError::NoComputeRenderer
        | crate::device::RenderDeviceError::NoAdapter(_)
        | crate::device::RenderDeviceError::Unsuitable(_) => GpuError::NoAdapter(e.to_string()),
        crate::device::RenderDeviceError::Device(msg) => GpuError::Device(msg),
    })?;
    let ainfo = rd.adapter_info();
    let has_f64 = rd.has_f64();
    let limits = rd.limits();
    let device = rd.device.clone();
    let queue = rd.queue.clone();

    let entry = |binding: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    };
    let ro = wgpu::BufferBindingType::Storage { read_only: true };
    let rw = wgpu::BufferBindingType::Storage { read_only: false };
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("omp-pde-gpu bgl"),
        entries: &[
            entry(0, wgpu::BufferBindingType::Uniform),
            entry(1, ro),
            entry(2, ro),
            entry(3, ro),
            entry(4, rw),
            entry(5, rw),
            entry(6, rw),
        ],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("omp-pde-gpu layout"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let info = GpuInfo {
        name: ainfo.name.clone(),
        backend: format!("{:?}", ainfo.backend),
        device_type: format!("{:?}", ainfo.device_type),
        has_f64,
        max_binding_bytes: limits.max_storage_buffer_binding_size.min(limits.max_buffer_size),
    };
    Ok(Ctx {
        rd,
        device,
        queue,
        info,
        limits,
        bgl,
        layout,
        pipes: [OnceLock::new(), OnceLock::new()],
        cache: Mutex::new(Vec::new()),
    })
}

impl Ctx {
    /// Compiled pipelines for a (resolved) precision.
    fn pipelines(&self, prec: Precision) -> Result<&[wgpu::ComputePipeline], GpuError> {
        let idx = usize::from(prec == Precision::F64);
        self.pipes[idx]
            .get_or_init(|| self.build_pipelines(prec == Precision::F64))
            .as_ref()
            .map(Vec::as_slice)
            .map_err(|e| GpuError::Device(e.clone()))
    }

    fn build_pipelines(&self, f64_arith: bool) -> Result<Vec<wgpu::ComputePipeline>, String> {
        // Shader and pipeline validation failures (for example an adapter that rejects `f64`) are captured in
        // error scopes (thread-local) instead of the uncaptured-error handler.
        let validation = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let internal = self.device.push_error_scope(wgpu::ErrorFilter::Internal);
        let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("omp-pde-gpu"),
            source: wgpu::ShaderSource::Wgsl(Cow::Owned(shaders::source(f64_arith))),
        });
        let pipes: Vec<wgpu::ComputePipeline> = shaders::ENTRIES
            .iter()
            .map(|name| {
                self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(name),
                    layout: Some(&self.layout),
                    module: &module,
                    entry_point: Some(name),
                    compilation_options: Default::default(),
                    cache: None,
                })
            })
            .collect();
        let e_int = pollster::block_on(internal.pop());
        let e_val = pollster::block_on(validation.pop());
        match e_val.or(e_int) {
            Some(e) => Err(format!("WGSL {} kernels: {e}", if f64_arith { "f64" } else { "f32" })),
            None => Ok(pipes),
        }
    }

    fn pipeline<'a>(&self, pipes: &'a [wgpu::ComputePipeline], name: &str) -> &'a wgpu::ComputePipeline {
        let i =
            shaders::ENTRIES.iter().position(|e| *e == name).unwrap_or_else(|| panic!("unknown GPU kernel '{name}'"));
        &pipes[i]
    }

    fn take_errors(&self) -> Result<(), GpuError> {
        if let Some(why) = self.rd.lost() {
            return Err(GpuError::Device(format!("device lost: {why}")));
        }
        let v = self.rd.take_errors();
        if v.is_empty() { Ok(()) } else { Err(GpuError::Device(v.join("; "))) }
    }

    fn max_binding(&self) -> u64 {
        self.limits.max_storage_buffer_binding_size.min(self.limits.max_buffer_size)
    }

    fn buffer_empty(&self, label: &str, usage: wgpu::BufferUsages, size: u64) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: size.max(16).next_multiple_of(4),
            usage,
            mapped_at_creation: false,
        })
    }

    fn buffer_with(&self, label: &str, usage: wgpu::BufferUsages, bytes: &[u8]) -> Result<wgpu::Buffer, GpuError> {
        let size = (bytes.len() as u64).max(16).next_multiple_of(4);
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage,
            mapped_at_creation: true,
        });
        {
            let mut view = buf
                .slice(..)
                .get_mapped_range_mut()
                .map_err(|e| GpuError::Device(format!("mapping '{label}' at creation: {e}")))?;
            // BufferViewMut is write-only in wgpu 30: write through a `WriteOnly` slice of exactly the data length
            view.slice(..bytes.len()).copy_from_slice(bytes);
        }
        buf.unmap();
        Ok(buf)
    }

    fn take_cached(&self, key: &PatternKey, row_ptr: &[usize], col_idx: &[usize]) -> Option<CachedEntry> {
        let mut guard = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        let pos = guard.iter().rposition(|e| e.key == *key && e.row_ptr == row_ptr && e.col_idx == col_idx)?;
        Some(guard.remove(pos))
    }

    fn put_cached(&self, entry: CachedEntry) {
        let mut guard = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        // Avoid retaining multiple very large matrices simultaneously in VRAM.
        let cap = if entry.key.nnz * es(entry.key.prec) > 64 * 1024 * 1024 { 1 } else { GPU_CSR_CACHE_CAP };
        while guard.len() >= cap {
            guard.remove(0);
        }
        guard.push(entry);
    }

    /// Maps `bytes` of a `MAP_READ` staging buffer and copies them out (blocks until the GPU is done).
    fn read_staging(&self, buf: &wgpu::Buffer, bytes: u64) -> Result<Vec<u8>, GpuError> {
        let slice = buf.slice(..bytes);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| GpuError::Device(format!("poll: {e}")))?;
        rx.recv()
            .map_err(|e| GpuError::Device(format!("map callback lost: {e}")))?
            .map_err(|e| GpuError::Device(format!("map_async: {e}")))?;
        let out = {
            let view = slice.get_mapped_range().map_err(|e| GpuError::Device(format!("get_mapped_range: {e}")))?;
            view.to_vec()
        };
        buf.unmap();
        self.take_errors()?;
        Ok(out)
    }
}

/// Information on the GPU the linear solvers would use, or why there is none. Initialises the device on first call.
pub fn status() -> Result<GpuInfo, GpuError> {
    context().map(|c| c.info.clone())
}

/// `Some(info)` when a usable adapter exists.
pub fn gpu_info() -> Option<GpuInfo> {
    status().ok()
}

/// `true` when a usable adapter exists (initialises the device on first call).
pub fn available() -> bool {
    status().is_ok()
}

// =====================================================================================================================
// Byte packing
// =====================================================================================================================

/// Typed host buffer cast directly to `&[u8]` via `bytemuck::cast_slice` without a second allocation.
enum PackedBuf {
    F32(Vec<f32>),
    F64(Vec<f64>),
}

impl PackedBuf {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        match self {
            PackedBuf::F32(v) => bytemuck::cast_slice(v),
            PackedBuf::F64(v) => bytemuck::cast_slice(v),
        }
    }
}

fn es(prec: Precision) -> usize {
    if prec == Precision::F64 { 8 } else { 4 }
}

/// `f64` values (times `scale`) in the kernel precision, with a single allocation.
fn pack(prec: Precision, vals: impl Iterator<Item = f64>, scale: f64) -> PackedBuf {
    if prec == Precision::F64 {
        PackedBuf::F64(vals.map(|x| x * scale).collect())
    } else {
        PackedBuf::F32(vals.map(|x| (x * scale) as f32).collect())
    }
}

fn unpack(prec: Precision, bytes: &[u8]) -> Vec<f64> {
    if prec == Precision::F64 {
        bytes.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect()
    } else {
        bytes.chunks_exact(4).map(|c| f64::from(f32::from_ne_bytes(c.try_into().unwrap()))).collect()
    }
}

// =====================================================================================================================
// GpuCsr
// =====================================================================================================================

/// Work buffers shared by the solvers; (re)allocated when a method needs more vector slots.
struct Work {
    nslots: usize,
    vecs: wgpu::Buffer,
    sc: wgpu::Buffer,
    vstage: wgpu::Buffer,
    sstage: wgpu::Buffer,
    bind: wgpu::BindGroup,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Grid {
    /// One invocation per row.
    Wide,
    /// A single workgroup (finalize kernels).
    One,
}

type Step = (&'static str, Grid);

const CG_INIT: &[Step] = &[("cg_init", Grid::Wide), ("cg_init_fin", Grid::One)];
const CG_ITER: &[Step] = &[
    ("spmv_p_v_pq", Grid::Wide),
    ("cg_alpha", Grid::One),
    ("cg_update", Grid::Wide),
    ("cg_beta", Grid::One),
    ("cg_p", Grid::Wide),
];
const BI_INIT: &[Step] = &[("bi_init", Grid::Wide), ("bi_init_fin", Grid::One)];
const BI_ITER: &[Step] = &[
    ("bi_p", Grid::Wide),
    ("spmv_ph_v_rv", Grid::Wide),
    ("bi_alpha", Grid::One),
    ("bi_s", Grid::Wide),
    ("spmv_sh_t_tt", Grid::Wide),
    ("bi_omega", Grid::One),
    ("bi_update", Grid::Wide),
    ("bi_fin", Grid::One),
];

/// A square CSR matrix resident on the GPU: the pattern and values are uploaded once, the work vectors are allocated
/// once and reused by every product and solve.
///
/// With `f32` kernels the values are stored scaled by `1 / max|a_ij|` (so they cannot overflow) and the solvers wrap
/// the kernels in `f64` iterative refinement; with `f64` kernels (adapters with `SHADER_F64`) the solvers run to the
/// requested tolerance directly. Both verify the final residual in `f64` on the CPU with the host matrix passed to
/// the solve, which must be the matrix that was uploaded (same values; see [`GpuCsr::update_values`]).
///
/// Thread safety: the object is `Sync`; concurrent calls serialize on the internal work buffers.
pub struct GpuCsr {
    ctx: Arc<Ctx>,
    prec: Precision,
    n: usize,
    nnz: usize,
    nparts: usize,
    /// Uploaded values are `a / scale` (`f32` kernels), `a` otherwise (`scale == 1`).
    scale: f64,
    row_ptr: wgpu::Buffer,
    col_idx: wgpu::Buffer,
    vals: wgpu::Buffer,
    params: wgpu::Buffer,
    work: Mutex<Option<Work>>,
}

impl GpuCsr {
    /// Uploads `a`. `precision` is resolved against the adapter (see [`Precision`]); `OMP_PDE_GPU_PRECISION` overrides
    /// `Precision::Auto`.
    pub fn new(a: &CsrMatrix<f64>, precision: Precision) -> Result<Self, GpuError> {
        let ctx = context()?;
        let requested = if precision == Precision::Auto {
            std::env::var("OMP_PDE_GPU_PRECISION").ok().and_then(|s| Precision::parse(&s)).unwrap_or(Precision::Auto)
        } else {
            precision
        };
        let prec = resolve_precision(requested, ctx.info.has_f64)?;
        let (n, nnz) = (a.nrows(), a.nnz());
        if a.nrows() != a.ncols() {
            return Err(GpuError::Unsupported(format!("matrix {}x{} is not square", a.nrows(), a.ncols())));
        }
        if n == 0 {
            return Err(GpuError::Unsupported("empty matrix".into()));
        }
        let nparts = n.div_ceil(WG);
        if nparts as u64 > u64::from(ctx.limits.max_compute_workgroups_per_dimension) {
            return Err(GpuError::TooLarge(format!(
                "{n} rows need {nparts} workgroups, the device allows {} per dimension",
                ctx.limits.max_compute_workgroups_per_dimension
            )));
        }
        if nnz >= u32::MAX as usize || n >= u32::MAX as usize / 16 {
            return Err(GpuError::TooLarge(format!("{n} rows / {nnz} entries exceed 32-bit indexing")));
        }
        if (nnz * es(prec)) as u64 > ctx.max_binding() {
            return Err(GpuError::TooLarge(format!(
                "{nnz} values need {} bytes, the device binds at most {}",
                nnz * es(prec),
                ctx.max_binding()
            )));
        }
        let scale = if prec == Precision::F64 {
            1.0
        } else {
            let m = a.values().iter().fold(0.0f64, |m, v| m.max(v.abs()));
            if m > 0.0 && m.is_finite() { m } else { 1.0 }
        };
        let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let rp: Vec<u32> = a.row_ptr().iter().map(|&v| v as u32).collect();
        let ci: Vec<u32> = a.col_idx().iter().map(|&v| v as u32).collect();
        let row_ptr = ctx.buffer_with("omp-pde-gpu row_ptr", storage, bytemuck::cast_slice(&rp))?;
        let col_idx = ctx.buffer_with("omp-pde-gpu col_idx", storage, bytemuck::cast_slice(&ci))?;
        let vals_packed = pack(prec, a.values().iter().copied(), 1.0 / scale);
        let vals = ctx.buffer_with("omp-pde-gpu vals", storage, vals_packed.as_bytes())?;
        let pr = [n as u32, n as u32, nparts as u32, 0];
        let params = ctx.buffer_with(
            "omp-pde-gpu params",
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            bytemuck::cast_slice(&pr),
        )?;
        ctx.take_errors()?;
        Ok(Self { ctx, prec, n, nnz, nparts, scale, row_ptr, col_idx, vals, params, work: Mutex::new(None) })
    }

    /// Arithmetic of the kernels (`F32` or `F64`, never `Auto`).
    pub fn precision(&self) -> Precision {
        self.prec
    }

    pub fn nrows(&self) -> usize {
        self.n
    }

    pub fn nnz(&self) -> usize {
        self.nnz
    }

    /// Adapter description.
    pub fn info(&self) -> &GpuInfo {
        &self.ctx.info
    }

    /// Replaces the values with those of `a`, which must have the same sparsity pattern (same dimensions and number
    /// of entries; the pattern itself is not compared). Cheap path for transient or nonlinear loops.
    pub fn update_values(&mut self, a: &CsrMatrix<f64>) -> Result<(), GpuError> {
        if a.nrows() != self.n || a.ncols() != self.n || a.nnz() != self.nnz {
            return Err(GpuError::Unsupported("update_values: different dimensions or number of entries".into()));
        }
        if self.prec == Precision::F32 {
            let m = a.values().iter().fold(0.0f64, |m, v| m.max(v.abs()));
            self.scale = if m > 0.0 && m.is_finite() { m } else { 1.0 };
        }
        let packed = pack(self.prec, a.values().iter().copied(), 1.0 / self.scale);
        self.ctx.queue.write_buffer(&self.vals, 0, packed.as_bytes());
        self.ctx.take_errors()
    }

    fn make_work(&self, nslots: usize) -> Result<Work, GpuError> {
        let ctx = &self.ctx;
        let e = es(self.prec);
        let vec_bytes = (nslots * self.n * e) as u64;
        if vec_bytes > ctx.max_binding() {
            return Err(GpuError::TooLarge(format!(
                "{nslots} work vectors of {} rows need {vec_bytes} bytes, the device binds at most {}",
                self.n,
                ctx.max_binding()
            )));
        }
        let st = wgpu::BufferUsages::STORAGE;
        let vecs = ctx.buffer_empty(
            "omp-pde-gpu vectors",
            st | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            vec_bytes,
        );
        let part = ctx.buffer_empty("omp-pde-gpu partials", st, (2 * self.nparts * e) as u64);
        let sc = ctx.buffer_empty(
            "omp-pde-gpu scalars",
            st | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            (SC_LEN * e) as u64,
        );
        let rd = wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST;
        let vstage = ctx.buffer_empty("omp-pde-gpu vector readback", rd, (self.n * e) as u64);
        let sstage = ctx.buffer_empty("omp-pde-gpu scalar readback", rd, (SC_LEN * e) as u64);
        let bind = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("omp-pde-gpu bind group"),
            layout: &ctx.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.row_ptr.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.col_idx.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: self.vals.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: vecs.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: part.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: sc.as_entire_binding() },
            ],
        });
        ctx.take_errors()?;
        Ok(Work { nslots, vecs, sc, vstage, sstage, bind })
    }

    /// Locks the work buffers, growing them to at least `nslots` vector slots.
    fn work(&self, nslots: usize) -> Result<std::sync::MutexGuard<'_, Option<Work>>, GpuError> {
        let mut g = self.work.lock().unwrap_or_else(|e| e.into_inner());
        if g.as_ref().is_none_or(|w| w.nslots < nslots) {
            *g = None; // free the old buffers first
            *g = Some(self.make_work(nslots)?);
        }
        Ok(g)
    }

    fn slot_offset(&self, slot: usize) -> u64 {
        (slot * self.n * es(self.prec)) as u64
    }

    /// Records `reps` repetitions of `steps` (and optionally `init` before them) into one compute pass.
    fn encode(
        &self,
        pipes: &[wgpu::ComputePipeline],
        w: &Work,
        enc: &mut wgpu::CommandEncoder,
        init: &[Step],
        iter: &[Step],
        reps: usize,
    ) {
        let mut pass =
            enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("omp-pde-gpu"), timestamp_writes: None });
        pass.set_bind_group(0, &w.bind, &[]);
        let wide = self.nparts as u32;
        let mut run = |steps: &[Step]| {
            for (name, grid) in steps {
                pass.set_pipeline(self.ctx.pipeline(pipes, name));
                pass.dispatch_workgroups(if *grid == Grid::Wide { wide } else { 1 }, 1, 1);
            }
        };
        run(init);
        for _ in 0..reps {
            run(iter);
        }
    }

    fn submit_and_read_scalars(&self, w: &Work, mut enc: wgpu::CommandEncoder) -> Result<Vec<f64>, GpuError> {
        let bytes = (SC_LEN * es(self.prec)) as u64;
        enc.copy_buffer_to_buffer(&w.sc, 0, &w.sstage, 0, bytes);
        self.ctx.queue.submit(std::iter::once(enc.finish()));
        Ok(unpack(self.prec, &self.ctx.read_staging(&w.sstage, bytes)?))
    }

    fn encoder(&self) -> wgpu::CommandEncoder {
        self.ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("omp-pde-gpu") })
    }

    fn read_slot(&self, w: &Work, slot: usize) -> Result<Vec<f64>, GpuError> {
        let bytes = (self.n * es(self.prec)) as u64;
        let mut enc = self.encoder();
        enc.copy_buffer_to_buffer(&w.vecs, self.slot_offset(slot), &w.vstage, 0, bytes);
        self.ctx.queue.submit(std::iter::once(enc.finish()));
        Ok(unpack(self.prec, &self.ctx.read_staging(&w.vstage, bytes)?))
    }

    /// `y = A x` on the GPU. With `f32` kernels `x` is rounded to single precision and the result carries a relative
    /// error of about `1e-7` (use the solvers, which refine in `f64`, when accuracy matters).
    pub fn spmv(&self, x: &[f64], y: &mut [f64]) -> Result<(), GpuError> {
        if x.len() != self.n || y.len() != self.n {
            return Err(GpuError::Unsupported(format!(
                "spmv: x {} and y {} must have {} entries",
                x.len(),
                y.len(),
                self.n
            )));
        }
        let pipes = self.ctx.pipelines(self.prec)?;
        let guard = self.work(NSLOTS_SPMV)?;
        let w = guard.as_ref().expect("work buffers");
        let x_packed = pack(self.prec, x.iter().copied(), 1.0);
        self.ctx.queue.write_buffer(&w.vecs, self.slot_offset(SLOT_X), x_packed.as_bytes());
        let mut enc = self.encoder();
        self.encode(pipes, w, &mut enc, &[("spmv_x_v", Grid::Wide)], &[], 0);
        let bytes = (self.n * es(self.prec)) as u64;
        enc.copy_buffer_to_buffer(&w.vecs, self.slot_offset(SLOT_V), &w.vstage, 0, bytes);
        self.ctx.queue.submit(std::iter::once(enc.finish()));
        let out = unpack(self.prec, &self.ctx.read_staging(&w.vstage, bytes)?);
        for (yi, oi) in y.iter_mut().zip(out) {
            *yi = oi * self.scale;
        }
        Ok(())
    }

    /// Preconditioned CG on the GPU for symmetric positive definite `a` (the matrix that was uploaded), Jacobi
    /// preconditioner when `jacobi`. `x` holds the initial guess and receives the solution; see [`GpuCsr`] for the
    /// precision handling. Stops at `||b - A x|| <= max(rtol ||b||, atol)` with the true `f64` residual.
    pub fn cg(
        &self,
        a: &CsrMatrix<f64>,
        b: &[f64],
        x: &mut [f64],
        jacobi: bool,
        opts: &SolverOptions,
    ) -> Result<SolveStats, GpuError> {
        self.krylov(GpuKrylov::Cg, a, b, x, jacobi, opts)
    }

    /// Right-preconditioned BiCGStab on the GPU for a general nonsingular `a`; arguments as [`GpuCsr::cg`].
    pub fn bicgstab(
        &self,
        a: &CsrMatrix<f64>,
        b: &[f64],
        x: &mut [f64],
        jacobi: bool,
        opts: &SolverOptions,
    ) -> Result<SolveStats, GpuError> {
        self.krylov(GpuKrylov::BiCgStab, a, b, x, jacobi, opts)
    }

    /// Solves with the chosen method (see [`GpuCsr::cg`]).
    pub fn krylov(
        &self,
        alg: GpuKrylov,
        a: &CsrMatrix<f64>,
        b: &[f64],
        x: &mut [f64],
        jacobi: bool,
        opts: &SolverOptions,
    ) -> Result<SolveStats, GpuError> {
        let t0 = Instant::now();
        let n = self.n;
        if a.nrows() != n || a.ncols() != n || a.nnz() != self.nnz || b.len() != n || x.len() != n {
            return Err(GpuError::Unsupported(format!(
                "solve: matrix {}x{} ({} entries), b {}, x {} do not match the uploaded {n}x{n} matrix ({} entries)",
                a.nrows(),
                a.ncols(),
                a.nnz(),
                b.len(),
                x.len(),
                self.nnz
            )));
        }
        let prec = self.prec;
        let e = es(prec);
        let name = format!(
            "{}+{}@gpu({} {}{})",
            alg.label(),
            if jacobi { "jacobi" } else { "none" },
            self.ctx.info.name,
            prec.label(),
            if prec == Precision::F32 { " refined" } else { "" }
        );

        let mut x64 = x.to_vec();
        let mut r = vec![0.0; n];
        a.residual(b, &x64, &mut r);
        let mut rn = norm2(&r);
        let bnorm = norm2(b);
        let target = if bnorm > 0.0 { (opts.rtol * bnorm).max(opts.atol) } else { (opts.rtol * rn).max(opts.atol) };
        let scale_h = if bnorm > 0.0 { bnorm } else { 1.0 };
        let mut hist = Vec::new();
        if opts.history {
            hist.push(rn / scale_h);
        }
        let mut iters = 0usize;
        let mut breakdown: Option<String> =
            if rn.is_finite() { None } else { Some("non-finite initial residual".into()) };

        if breakdown.is_none() && rn > target && opts.max_iter > 0 {
            let pipes = self.ctx.pipelines(prec)?;
            let (nslots, init, iter) = match alg {
                GpuKrylov::Cg => (NSLOTS_CG, CG_INIT, CG_ITER),
                GpuKrylov::BiCgStab => (NSLOTS_BICGSTAB, BI_INIT, BI_ITER),
            };
            let guard = self.work(nslots)?;
            let w = guard.as_ref().expect("work buffers");

            // Jacobi: D^-1 of the stored (scaled) matrix, so d / scale -> scale / d.
            let diag = a.diagonal();
            let di = diag.iter().map(|&d| if jacobi && d != 0.0 && d.is_finite() { self.scale / d } else { 1.0 });
            let di_packed = pack(prec, di, 1.0);
            self.ctx.queue.write_buffer(&w.vecs, self.slot_offset(SLOT_DI), di_packed.as_bytes());

            let max_outer = if prec == Precision::F32 {
                if self.ctx.info.has_f64 { F32_MAX_OUTER } else { F32_NO_F64_MAX_OUTER }
            } else {
                F64_MAX_OUTER
            };
            let mut outer = 0usize;
            let mut marginal_passes = 0usize;
            while rn > target && iters < opts.max_iter && outer < max_outer {
                outer += 1;
                // Inner problem  A_s e = r / ||r||  (A_s = A / scale), so  A d = r  with  d = (||r|| / scale) e.
                let want = 0.5 * target / rn;
                let inner_rtol = if prec == Precision::F32 { want.max(F32_INNER_RTOL) } else { want };
                let remaining = opts.max_iter - iters;
                let b_packed = pack(prec, r.iter().copied(), 1.0 / rn);
                self.ctx.queue.write_buffer(&w.vecs, self.slot_offset(SLOT_B), b_packed.as_bytes());
                let mut sc0 = [0.0f64; SC_LEN];
                sc0[SC_T2] = inner_rtol * inner_rtol;
                sc0[SC_MAXIT] = remaining as f64;
                let sc_packed = pack(prec, sc0.into_iter(), 1.0);
                self.ctx.queue.write_buffer(&w.sc, 0, sc_packed.as_bytes());

                let (mut batch, mut first) = (4usize, true);
                let (mut best, mut since) = (f64::INFINITY, 0usize);
                let stall_iters = stall_window(n);
                let mut inner_note: Option<String> = None;
                let (flag, inner_its) = loop {
                    let mut enc = self.encoder();
                    if first {
                        enc.clear_buffer(&w.vecs, self.slot_offset(SLOT_X), Some((n * e) as u64));
                    }
                    let init_steps: &[Step] = if first { init } else { &[] };
                    self.encode(pipes, w, &mut enc, init_steps, iter, batch);
                    first = false;
                    let s = self.submit_and_read_scalars(w, enc)?;
                    let (rr, its, flag) = (s[SC_RR], s[SC_ITERS], s[SC_FLAG]);
                    if !rr.is_finite() {
                        inner_note = Some("non-finite residual in the GPU iteration".into());
                        break (2.0, its);
                    }
                    if flag != 0.0 {
                        break (flag, its);
                    }
                    if rr < 0.81 * best {
                        best = rr;
                        since = 0;
                    } else {
                        since += batch;
                        if since >= stall_iters {
                            inner_note = Some(format!("the GPU {} iteration stalled", prec.label()));
                            break (2.0, its);
                        }
                    }
                    batch = (batch * 2).min(32);
                };
                iters += inner_its as usize;

                // correction d = (||r|| / scale) e, accepted only when finite and an improvement
                let ev = self.read_slot(w, SLOT_X)?;
                let c = rn / self.scale;
                let mut accepted = false;
                if ev.iter().all(|v| v.is_finite()) {
                    let trial: Vec<f64> = x64.iter().zip(&ev).map(|(xi, ei)| xi + c * ei).collect();
                    a.residual(b, &trial, &mut r);
                    let rn_new = norm2(&r);
                    if rn_new.is_finite() && rn_new < rn {
                        x64 = trial;
                        let progress = rn_new / rn;
                        rn = rn_new;
                        accepted = true;
                        if opts.history {
                            hist.push(rn / scale_h);
                        }
                        if rn > target && prec == Precision::F32 {
                            if progress > F32_NO_F64_STALL_PROGRESS {
                                marginal_passes += 1;
                            } else {
                                marginal_passes = 0;
                            }
                            if (progress > F32_MIN_PROGRESS && flag != 3.0)
                                || (!self.ctx.info.has_f64
                                    && ((flag == 2.0 && progress > F32_NO_F64_STALL_PROGRESS) || marginal_passes >= 2))
                            {
                                breakdown = Some(format!(
                                    "single-precision refinement stagnated at relative residual {:.2e} (the system is too ill-conditioned for f32 kernels)",
                                    rn / scale_h
                                ));
                            }
                        }
                    }
                }
                if !accepted {
                    a.residual(b, &x64, &mut r); // restore the residual of the kept iterate
                    breakdown = Some(inner_note.unwrap_or_else(|| "the GPU solve did not improve the iterate".into()));
                } else if breakdown.is_none() && flag == 2.0 && rn > target {
                    breakdown = Some(inner_note.unwrap_or_else(|| {
                        format!("{} broke down on the GPU (operator not suitable: non-positive curvature or zero inner product)", alg.label())
                    }));
                }
                if breakdown.is_some() {
                    break;
                }
            }
        }

        x.copy_from_slice(&x64);
        let converged = breakdown.is_none() && rn <= target;
        let reason = match breakdown {
            Some(m) if !converged => StopReason::Breakdown(m),
            _ if converged => StopReason::Converged,
            _ => StopReason::MaxIterations,
        };
        Ok(SolveStats {
            method: name,
            converged,
            reason,
            iterations: iters,
            residual_norm: rn,
            rhs_norm: bnorm,
            relative_residual: rn / scale_h,
            history: hist,
            solve_time: t0.elapsed().as_secs_f64(),
        })
    }
}

/// The GPU product as a [`LinearOperator`], for the CPU Krylov loops (GMRES, MINRES, CPU preconditioners). Every
/// `apply` uploads `x` and reads `y` back, so this pays off only when the product dominates; with `f32` kernels the
/// operator carries single-precision rounding.
///
/// # Panics
/// `apply` panics when the GPU operation fails, because the trait has no error channel.
impl LinearOperator<f64> for GpuCsr {
    fn nrows(&self) -> usize {
        self.n
    }
    fn ncols(&self) -> usize {
        self.n
    }
    fn apply(&self, x: &[f64], y: &mut [f64]) {
        self.spmv(x, y).unwrap_or_else(|e| panic!("GPU spmv failed: {e}"));
    }
}

// =====================================================================================================================
// One-call entry point
// =====================================================================================================================

/// Tries to solve `A x = b` on the GPU. Returns `None` when the caller should use the CPU solvers: `device` is
/// [`Device::Cpu`], the scalar is complex, the system is below the [`Device::Auto`] threshold, there is no usable
/// adapter, the system does not fit the device, or the GPU iteration broke down or stagnated (then `x` holds the
/// best iterate found, a valid initial guess for the CPU). Returns the statistics, converged or not, otherwise.
///
/// Reuses a context-cached [`GpuCsr`] (and its GPU work buffers) via [`GpuCsr::update_values`] whenever the sparsity
/// pattern matches a recent call; hold a [`GpuCsr`] yourself when you want explicit lifetime control.
pub fn try_solve<T: Scalar>(
    a: &CsrMatrix<T>,
    b: &[T],
    x: &mut [T],
    alg: GpuKrylov,
    jacobi: bool,
    opts: &SolverOptions,
    device: Device,
) -> Option<SolveStats> {
    if T::IS_COMPLEX || !wants_gpu(device, a.nrows(), a.nnz(), auto_min_nnz()) {
        return None;
    }
    let a64 = (a as &dyn Any).downcast_ref::<CsrMatrix<f64>>()?;
    let ctx = match context() {
        Ok(c) => c,
        Err(e) => {
            note_fallback(device, &e);
            return None;
        }
    };
    let requested =
        std::env::var("OMP_PDE_GPU_PRECISION").ok().and_then(|s| Precision::parse(&s)).unwrap_or(Precision::Auto);
    let prec = match resolve_precision(requested, ctx.info.has_f64) {
        Ok(p) => p,
        Err(e) => {
            note_fallback(device, &e);
            return None;
        }
    };
    let key = PatternKey::of(a64, prec);
    let entry = if let Some(mut cached) = ctx.take_cached(&key, a64.row_ptr(), a64.col_idx()) {
        if let Err(e) = cached.gpu.update_values(a64) {
            note_fallback(device, &e);
            return None;
        }
        cached
    } else {
        let gpu = match GpuCsr::new(a64, prec) {
            Ok(m) => m,
            Err(e) => {
                note_fallback(device, &e);
                return None;
            }
        };
        CachedEntry { key, row_ptr: a64.row_ptr().to_vec(), col_idx: a64.col_idx().to_vec(), gpu }
    };
    let b64: Vec<f64> = b.iter().map(|v| v.re()).collect();
    let mut x64: Vec<f64> = x.iter().map(|v| v.re()).collect();
    match entry.gpu.krylov(alg, a64, &b64, &mut x64, jacobi, opts) {
        Ok(stats) => {
            ctx.put_cached(entry);
            if x64.iter().all(|v| v.is_finite()) {
                for (xi, v) in x.iter_mut().zip(&x64) {
                    *xi = T::from_f64(*v);
                }
            }
            if matches!(stats.reason, StopReason::Breakdown(_)) { None } else { Some(stats) }
        }
        Err(e) => {
            note_fallback(device, &e);
            None
        }
    }
}

/// Explains once per process why an explicitly requested GPU solve fell back to the CPU.
fn note_fallback(device: Device, e: &GpuError) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    if device == Device::Gpu && !matches!(e, GpuError::Disabled) {
        ONCE.call_once(|| eprintln!("omp pde: GPU linear solve not used ({e}); falling back to the CPU solvers"));
    }
}
