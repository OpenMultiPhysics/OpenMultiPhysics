//! Capability detection of a graphics adapter for the renderer, and the device request that follows from it.
//!
//! One adapter yields one [`GpuCaps`]: which **geometry path** (mesh shaders `Ms`, compute + indirect draw `Cx`,
//! CPU projection `Cpu`) and which **tracing tier** (`T2` hardware ray queries, `T1` compute-shader BVH traversal,
//! none) it can run, the limits the paths need, and why a tier is missing. The report is serializable (it goes
//! into the sidecar JSON of `omp-cli render-spike` / `render` and into the status line of the 3D view).
//!
//! Rules:
//! * Decisions use `adapter.features()` and `adapter.limits()` only. No vendor-ID tests.
//! * Hardware features are optional. [`device_descriptor`] requests exactly the optional features the adapter
//!   reports, so an adapter without them gets the same device request as without this module.
//! * `OMP_RENDER_NO_MS=1` and `OMP_RENDER_NO_RQ=1` force the compute fallbacks (testing, and as a workaround for
//!   driver problems).
//! * This file (and `wbm/src/gpu.rs`) is the only place that touches the experimental feature bits and the
//!   `ExperimentalFeatures` token, so a wgpu upgrade changes few files.

use serde::{Deserialize, Serialize};

/// How triangles reach the screen.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum GeometryPath {
    /// Task + mesh shaders (`EXPERIMENTAL_MESH_SHADER`).
    Ms,
    /// Compute pass writing vertex / index buffers + indirect draw (any adapter with compute shaders).
    Cx,
    /// CPU projection of the 3D view (today's path, `glow`, last resort).
    Cpu,
}

/// How rays are traced.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TracingTier {
    /// Hardware ray queries (`EXPERIMENTAL_RAY_QUERY`; Vulkan and Metal in wgpu 30, not DX12).
    T2,
    /// Compute-shader BVH traversal.
    T1,
    /// No tracing (no compute shaders, or too few storage buffers).
    None,
}

/// In what form a mesh-shader entry point reaches the backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MeshSource {
    /// WGSL through naga.
    Wgsl,
    /// MSL / HLSL through `create_shader_module_passthrough` (needs `PASSTHROUGH_SHADERS`).
    Passthrough,
    /// Not available on this backend.
    None,
}

/// Which source language a backend takes for mesh shaders. On Metal, naga 30 writes MSL 3.0
/// mesh shaders from WGSL, so no passthrough source is needed there (measured with the passthrough probe of `geom::ms`).
pub fn mesh_source_for_backend(backend: wgpu::Backend) -> MeshSource {
    match backend {
        wgpu::Backend::Vulkan | wgpu::Backend::Metal => MeshSource::Wgsl,
        wgpu::Backend::Dx12 => MeshSource::Passthrough,
        _ => MeshSource::None,
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AdapterSummary {
    pub backend: String,
    pub name: String,
    pub device_type: String,
    pub driver: String,
    pub driver_info: String,
}

/// Hardware features the adapter reports (before the environment overrides).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct FeatureSupport {
    pub mesh_shader: bool,
    pub mesh_shader_points: bool,
    pub ray_query: bool,
    pub passthrough_shaders: bool,
    pub timestamp_query: bool,
    pub subgroup: bool,
    pub indirect_first_instance: bool,
    pub compute_shaders: bool,
    pub indirect_execution: bool,
}

/// The mesh-shader limits of `wgpu::Limits` (0 when the adapter has no mesh shaders).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MeshLimits {
    pub max_task_workgroup_total_count: u32,
    pub max_task_workgroups_per_dimension: u32,
    pub max_mesh_workgroup_total_count: u32,
    pub max_mesh_workgroups_per_dimension: u32,
    pub max_task_invocations_per_workgroup: u32,
    pub max_task_invocations_per_dimension: u32,
    pub max_mesh_invocations_per_workgroup: u32,
    pub max_mesh_invocations_per_dimension: u32,
    pub max_task_payload_size: u32,
    pub max_mesh_output_vertices: u32,
    pub max_mesh_output_primitives: u32,
    pub max_mesh_output_layers: u32,
    pub max_mesh_multiview_view_count: u32,
}

impl MeshLimits {
    fn from_limits(l: &wgpu::Limits) -> Self {
        Self {
            max_task_workgroup_total_count: l.max_task_workgroup_total_count,
            max_task_workgroups_per_dimension: l.max_task_workgroups_per_dimension,
            max_mesh_workgroup_total_count: l.max_mesh_workgroup_total_count,
            max_mesh_workgroups_per_dimension: l.max_mesh_workgroups_per_dimension,
            max_task_invocations_per_workgroup: l.max_task_invocations_per_workgroup,
            max_task_invocations_per_dimension: l.max_task_invocations_per_dimension,
            max_mesh_invocations_per_workgroup: l.max_mesh_invocations_per_workgroup,
            max_mesh_invocations_per_dimension: l.max_mesh_invocations_per_dimension,
            max_task_payload_size: l.max_task_payload_size,
            max_mesh_output_vertices: l.max_mesh_output_vertices,
            max_mesh_output_primitives: l.max_mesh_output_primitives,
            max_mesh_output_layers: l.max_mesh_output_layers,
            max_mesh_multiview_view_count: l.max_mesh_multiview_view_count,
        }
    }

    /// Copies these limits into a limits request.
    fn apply(&self, l: &mut wgpu::Limits) {
        l.max_task_workgroup_total_count = self.max_task_workgroup_total_count;
        l.max_task_workgroups_per_dimension = self.max_task_workgroups_per_dimension;
        l.max_mesh_workgroup_total_count = self.max_mesh_workgroup_total_count;
        l.max_mesh_workgroups_per_dimension = self.max_mesh_workgroups_per_dimension;
        l.max_task_invocations_per_workgroup = self.max_task_invocations_per_workgroup;
        l.max_task_invocations_per_dimension = self.max_task_invocations_per_dimension;
        l.max_mesh_invocations_per_workgroup = self.max_mesh_invocations_per_workgroup;
        l.max_mesh_invocations_per_dimension = self.max_mesh_invocations_per_dimension;
        l.max_task_payload_size = self.max_task_payload_size;
        l.max_mesh_output_vertices = self.max_mesh_output_vertices;
        l.max_mesh_output_primitives = self.max_mesh_output_primitives;
        l.max_mesh_output_layers = self.max_mesh_output_layers;
        l.max_mesh_multiview_view_count = self.max_mesh_multiview_view_count;
    }
}

/// Buffer and compute limits the renderer sizes its buffers and dispatches by.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct StorageLimits {
    pub max_storage_buffer_binding_size: u64,
    pub max_buffer_size: u64,
    pub max_storage_buffers_per_shader_stage: u32,
    pub max_bind_groups: u32,
    pub max_compute_workgroup_storage_size: u32,
    pub max_compute_invocations_per_workgroup: u32,
    pub max_compute_workgroup_size_x: u32,
    pub max_compute_workgroups_per_dimension: u32,
    pub max_texture_dimension_2d: u32,
}

/// Environment overrides in force.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct Overrides {
    /// `OMP_RENDER_NO_MS=1`: do not use mesh shaders.
    pub no_ms: bool,
    /// `OMP_RENDER_NO_RQ=1`: do not use hardware ray queries.
    pub no_rq: bool,
}

impl Overrides {
    pub fn from_env() -> Self {
        let on = |k: &str| {
            std::env::var(k)
                .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
        };
        Self { no_ms: on("OMP_RENDER_NO_MS"), no_rq: on("OMP_RENDER_NO_RQ") }
    }
}

/// The result of capability detection for one adapter.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GpuCaps {
    pub adapter: AdapterSummary,
    /// Geometry path the renderer would use on this adapter (after the overrides).
    pub geometry_path: GeometryPath,
    /// Tracing tier the renderer would use (after the overrides).
    pub tracing_tier: TracingTier,
    /// What the hardware offers, before the overrides: the best geometry path and tracing tier.
    pub hardware_geometry_path: GeometryPath,
    pub hardware_tracing_tier: TracingTier,
    /// Source language of the mesh-shader entry points on this backend.
    pub mesh_source: MeshSource,
    pub features: FeatureSupport,
    pub mesh_limits: MeshLimits,
    pub limits: StorageLimits,
    pub overrides: Overrides,
    /// Why a better path or tier is not offered (one line each).
    pub notes: Vec<String>,
}

/// The integrator needs exactly this many storage buffers per compute stage.
pub const MIN_STORAGE_BUFFERS_T1: u32 = 8;
/// A meshlet of 64 vertices and 124 triangles (the builder's default caps) must fit the mesh stage output.
pub const MESHLET_MAX_VERTICES: u32 = 64;
pub const MESHLET_MAX_TRIANGLES: u32 = 124;

/// Returns `true` when `adapter` is running on DirectX 12 with the legacy FXC (Shader Model 5.1)
/// compiler instead of DXC (Shader Model 6.0+).
///
/// FXC cannot reliably compile large compute megakernels in release builds and may hang or run out
/// of memory during pipeline creation.
pub fn is_dx12_fxc(adapter: &wgpu::Adapter) -> bool {
    if adapter.get_info().backend != wgpu::Backend::Dx12 {
        return false;
    }
    if std::env::var("WGPU_DX12_COMPILER").is_ok_and(|v| v.trim().eq_ignore_ascii_case("fxc")) {
        return true;
    }
    let feats = adapter.features();
    // In wgpu's DX12 backend, SUBGROUP requires Shader Model >= 6.0 (WaveOps, mandatory for SM 6.0),
    // SHADER_F16 requires >= 6.2, and EXPERIMENTAL_RAY_QUERY / EXPERIMENTAL_MESH_SHADER require >= 6.5.
    // All require DXC; if none is reported on DX12, wgpu fell back to FXC (SM 5.1).
    if feats.intersects(
        wgpu::Features::SUBGROUP
            | wgpu::Features::SHADER_F16
            | wgpu::Features::EXPERIMENTAL_RAY_QUERY
            | wgpu::Features::EXPERIMENTAL_MESH_SHADER,
    ) {
        return false;
    }
    #[cfg(windows)]
    {
        static HAS_DXC_DLL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let _ = *HAS_DXC_DLL.get_or_init(|| {
            // SAFETY: probing whether dxcompiler.dll is loadable on the system or app search path.
            unsafe { libloading::Library::new("dxcompiler.dll").is_ok() }
        });
    }
    true
}

impl GpuCaps {
    /// Detects the capabilities of `adapter` with the overrides of the environment.
    pub fn from_adapter(adapter: &wgpu::Adapter) -> Self {
        Self::from_adapter_with(adapter, Overrides::from_env())
    }

    pub fn from_adapter_with(adapter: &wgpu::Adapter, overrides: Overrides) -> Self {
        let info = adapter.get_info();
        let feats = adapter.features();
        let limits = adapter.limits();
        let down = adapter.get_downlevel_capabilities();
        let features = FeatureSupport {
            mesh_shader: feats.contains(wgpu::Features::EXPERIMENTAL_MESH_SHADER),
            mesh_shader_points: feats.contains(wgpu::Features::EXPERIMENTAL_MESH_SHADER_POINTS),
            ray_query: feats.contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY),
            passthrough_shaders: feats.contains(wgpu::Features::PASSTHROUGH_SHADERS),
            timestamp_query: feats.contains(wgpu::Features::TIMESTAMP_QUERY),
            subgroup: feats.contains(wgpu::Features::SUBGROUP),
            indirect_first_instance: feats.contains(wgpu::Features::INDIRECT_FIRST_INSTANCE),
            compute_shaders: down.flags.contains(wgpu::DownlevelFlags::COMPUTE_SHADERS),
            indirect_execution: down.flags.contains(wgpu::DownlevelFlags::INDIRECT_EXECUTION),
        };
        let mesh_limits = MeshLimits::from_limits(&limits);
        let storage = StorageLimits {
            max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size,
            max_buffer_size: limits.max_buffer_size,
            max_storage_buffers_per_shader_stage: limits.max_storage_buffers_per_shader_stage,
            max_bind_groups: limits.max_bind_groups,
            max_compute_workgroup_storage_size: limits.max_compute_workgroup_storage_size,
            max_compute_invocations_per_workgroup: limits.max_compute_invocations_per_workgroup,
            max_compute_workgroup_size_x: limits.max_compute_workgroup_size_x,
            max_compute_workgroups_per_dimension: limits.max_compute_workgroups_per_dimension,
            max_texture_dimension_2d: limits.max_texture_dimension_2d,
        };

        let mut notes = Vec::new();
        let mesh_source = mesh_source_for_backend(info.backend);
        if is_dx12_fxc(adapter) {
            notes.push(
                "DirectX 12 is using legacy FXC (Shader Model 5.1; DXC / dxcompiler.dll unavailable)".to_string(),
            );
        }

        // tracing tier of the hardware
        let t1_ok = features.compute_shaders
            && storage.max_storage_buffers_per_shader_stage >= MIN_STORAGE_BUFFERS_T1
            && storage.max_compute_invocations_per_workgroup >= 64;
        if !t1_ok {
            notes.push(format!(
                "T1 needs compute shaders, {MIN_STORAGE_BUFFERS_T1} storage buffers per stage and 64 invocations per workgroup (adapter: compute {}, storage buffers {}, invocations {})",
                features.compute_shaders, storage.max_storage_buffers_per_shader_stage, storage.max_compute_invocations_per_workgroup
            ));
        }
        let hw_tier = if features.ray_query && t1_ok {
            TracingTier::T2
        } else if t1_ok {
            TracingTier::T1
        } else {
            TracingTier::None
        };
        if !features.ray_query {
            notes.push(format!("no hardware ray queries (EXPERIMENTAL_RAY_QUERY is not reported on {})", info.backend));
        }

        // geometry path of the hardware
        let cx_ok = features.compute_shaders && features.indirect_execution;
        let ms_limits_ok = mesh_limits.max_mesh_output_vertices >= MESHLET_MAX_VERTICES
            && mesh_limits.max_mesh_output_primitives >= MESHLET_MAX_TRIANGLES
            && mesh_limits.max_mesh_invocations_per_workgroup >= 32
            && mesh_limits.max_task_payload_size >= 64;
        let ms_source_ok = match mesh_source {
            MeshSource::Wgsl => true,
            MeshSource::Passthrough => features.passthrough_shaders,
            MeshSource::None => false,
        };
        let ms_ok = features.mesh_shader && ms_limits_ok && ms_source_ok;
        if features.mesh_shader && !ms_limits_ok {
            notes.push(format!(
                "mesh limits too small for {MESHLET_MAX_VERTICES}-vertex / {MESHLET_MAX_TRIANGLES}-triangle meshlets (vertices {}, primitives {})",
                mesh_limits.max_mesh_output_vertices, mesh_limits.max_mesh_output_primitives
            ));
        }
        if features.mesh_shader && !ms_source_ok {
            notes.push(format!(
                "mesh shaders on {} need passthrough shaders, which the adapter does not report",
                info.backend
            ));
        }
        if !features.mesh_shader {
            notes.push("no mesh shaders (EXPERIMENTAL_MESH_SHADER is not reported)".to_string());
        }
        let hw_geom = if ms_ok {
            GeometryPath::Ms
        } else if cx_ok {
            GeometryPath::Cx
        } else {
            GeometryPath::Cpu
        };

        // overrides
        let mut tier = hw_tier;
        if overrides.no_rq && tier == TracingTier::T2 {
            tier = TracingTier::T1;
            notes.push("OMP_RENDER_NO_RQ=1: ray queries are not used".to_string());
        }
        let mut geom = hw_geom;
        if overrides.no_ms && geom == GeometryPath::Ms {
            geom = if cx_ok { GeometryPath::Cx } else { GeometryPath::Cpu };
            notes.push("OMP_RENDER_NO_MS=1: mesh shaders are not used".to_string());
        }

        Self {
            adapter: AdapterSummary {
                backend: format!("{:?}", info.backend),
                name: info.name.clone(),
                device_type: format!("{:?}", info.device_type),
                driver: info.driver.clone(),
                driver_info: info.driver_info.clone(),
            },
            geometry_path: geom,
            tracing_tier: tier,
            hardware_geometry_path: hw_geom,
            hardware_tracing_tier: hw_tier,
            mesh_source,
            features,
            mesh_limits,
            limits: storage,
            overrides,
            notes,
        }
    }

    /// One line for logs and status lines.
    pub fn summary_line(&self) -> String {
        format!(
            "{} [{} / {}] geometry {:?}, tracing {:?}",
            self.adapter.name, self.adapter.backend, self.adapter.device_type, self.geometry_path, self.tracing_tier
        )
    }
}

/// Adapter-independent switches of a device request.
#[derive(Clone, Copy, Debug)]
pub struct DeviceWant {
    /// Request mesh shaders when the adapter reports them (and the path is not disabled).
    pub mesh_shaders: bool,
    /// Request ray queries when the adapter reports them (and the path is not disabled).
    pub ray_queries: bool,
    /// Request `TIMESTAMP_QUERY` for GPU timing when reported.
    pub timestamps: bool,
}

impl Default for DeviceWant {
    fn default() -> Self {
        Self { mesh_shaders: true, ray_queries: true, timestamps: true }
    }
}

/// What a device request asks for, to be stored next to the device.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct DeviceRequest {
    pub mesh_shaders: bool,
    pub mesh_shader_points: bool,
    pub ray_queries: bool,
    pub passthrough_shaders: bool,
    pub timestamps: bool,
    pub max_storage_buffer_binding_size: u64,
    pub max_storage_buffers_per_shader_stage: u32,
    /// Experimental features are requested (the `ExperimentalFeatures` token is set).
    pub experimental: bool,
}

/// The device descriptor for `adapter`: the base limits of wgpu raised to what the adapter reports for storage
/// binding size and storage buffers per stage (at most 16), plus the optional features of `want` that the adapter
/// reports and `caps` does not disable. An adapter without any of them gets the default request (this is also
/// what `wbm/src/gpu.rs` should return per adapter).
pub fn device_descriptor(
    adapter: &wgpu::Adapter,
    caps: &GpuCaps,
    want: DeviceWant,
    label: &'static str,
) -> (wgpu::DeviceDescriptor<'static>, DeviceRequest) {
    let limits = adapter.limits();
    let mut required = if adapter.get_info().backend == wgpu::Backend::Gl {
        wgpu::Limits::downlevel_webgl2_defaults()
    } else {
        wgpu::Limits::default()
    };
    // raise renderer-relevant limits up to what the adapter supports, then clamp every field strictly within adapter.limits()
    required.max_storage_buffer_binding_size = limits.max_storage_buffer_binding_size;
    required.max_buffer_size = limits.max_buffer_size;
    required.max_storage_buffers_per_shader_stage = limits.max_storage_buffers_per_shader_stage.min(16);
    required.max_compute_workgroup_storage_size = limits.max_compute_workgroup_storage_size;
    required.max_compute_invocations_per_workgroup = limits.max_compute_invocations_per_workgroup;
    required.max_compute_workgroup_size_x = limits.max_compute_workgroup_size_x;
    required.max_compute_workgroups_per_dimension = limits.max_compute_workgroups_per_dimension;
    required.max_texture_dimension_2d = limits.max_texture_dimension_2d.min(16384);
    required = required.or_worse_values_from(&limits);

    let mut features = wgpu::Features::empty();
    let mut req = DeviceRequest::default();
    let use_ms = want.mesh_shaders && caps.hardware_geometry_path == GeometryPath::Ms && !caps.overrides.no_ms;
    let use_rq = want.ray_queries && caps.hardware_tracing_tier == TracingTier::T2 && !caps.overrides.no_rq;
    if use_ms {
        features |= wgpu::Features::EXPERIMENTAL_MESH_SHADER;
        req.mesh_shaders = true;
        if caps.features.mesh_shader_points {
            features |= wgpu::Features::EXPERIMENTAL_MESH_SHADER_POINTS;
            req.mesh_shader_points = true;
        }
        if caps.mesh_source == MeshSource::Passthrough || caps.features.passthrough_shaders {
            // the passthrough path is kept available for the MSL / HLSL entry points
            features |= wgpu::Features::PASSTHROUGH_SHADERS;
            req.passthrough_shaders = true;
        }
        MeshLimits::from_limits(&limits).apply(&mut required);
    }
    if use_rq {
        features |= wgpu::Features::EXPERIMENTAL_RAY_QUERY;
        req.ray_queries = true;
        required = required.using_acceleration_structure_values(limits.clone());
    }
    required = required.or_worse_values_from(&limits);
    if want.timestamps && caps.features.timestamp_query {
        features |= wgpu::Features::TIMESTAMP_QUERY;
        req.timestamps = true;
    }
    req.max_storage_buffer_binding_size = required.max_storage_buffer_binding_size;
    req.max_storage_buffers_per_shader_stage = required.max_storage_buffers_per_shader_stage;

    let experimental = features.intersects(wgpu::Features::all_experimental_mask());
    req.experimental = experimental;
    let desc = wgpu::DeviceDescriptor {
        label: Some(label),
        required_features: features,
        required_limits: required,
        // SAFETY (the contract of the token): experimental features may contain bugs that show as undefined
        // behavior. They are requested only on adapters that report them, only for the paths of this renderer that
        // each have a compute fallback, and `OMP_RENDER_NO_MS` / `OMP_RENDER_NO_RQ` switch them off.
        experimental_features: if experimental {
            unsafe { wgpu::ExperimentalFeatures::enabled() }
        } else {
            wgpu::ExperimentalFeatures::disabled()
        },
        ..Default::default()
    };
    (desc, req)
}
