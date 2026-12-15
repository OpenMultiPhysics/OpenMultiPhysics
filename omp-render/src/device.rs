//! Headless wgpu device for the renderer (no window, no surface): used by `omp-cli render*`, the tests and the export
//! of the desktop application.
//!
//! The backend follows `OMP_RENDERER` (or `WBM_RENDERER`) exactly as `wbm/src/gpu.rs` reads it: `wgpu` / `auto` /
//! `default` (all backends, the instance's own environment handling such as `WGPU_BACKEND` applies), `dx12`,
//! `vulkan`, `metal`, `gl` (that backend only), `glow` (the OpenGL renderer of eframe: it has no compute shaders, so
//! no GPU renderer is created). Only the optional features and limits that the adapter reports are requested (see
//! [`super::gpu_caps::device_descriptor`]).

use super::gpu_caps::{DeviceRequest, DeviceWant, GpuCaps, device_descriptor};
use std::sync::{Arc, Mutex};

/// Why no device could be created.
#[derive(Debug, Clone)]
pub enum RenderDeviceError {
    /// `OMP_RENDERER=glow`: no compute shaders, only the CPU raster is offered.
    NoComputeRenderer,
    /// No adapter on the selected backends.
    NoAdapter(String),
    /// The adapter exists but cannot run the renderer (no compute shaders, too few storage buffers, software adapter
    /// not allowed).
    Unsuitable(String),
    /// `request_device` failed.
    Device(String),
}

impl std::fmt::Display for RenderDeviceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoComputeRenderer => write!(f, "OMP_RENDERER=glow selects the OpenGL renderer, which has no compute shaders"),
            Self::NoAdapter(e) => write!(f, "no graphics adapter: {e}"),
            Self::Unsuitable(e) => write!(f, "adapter cannot run the renderer: {e}"),
            Self::Device(e) => write!(f, "cannot create the graphics device: {e}"),
        }
    }
}

impl std::error::Error for RenderDeviceError {}

/// The renderer name the user asked for through the environment, lower case.
pub fn requested_renderer() -> Option<String> {
    ["OMP_RENDERER", "WBM_RENDERER"].iter().find_map(|k| std::env::var(k).ok()).map(|s| s.trim().to_lowercase()).filter(|s| !s.is_empty())
}

/// The backends selected by `OMP_RENDERER`, or `None` when the instance should decide (default, `WGPU_BACKEND`).
fn backends_from_choice(choice: Option<&str>) -> Result<Option<wgpu::Backends>, RenderDeviceError> {
    Ok(match choice {
        Some("glow") => return Err(RenderDeviceError::NoComputeRenderer),
        Some("dx12" | "d3d12") => Some(wgpu::Backends::DX12),
        Some("vulkan" | "vk") => Some(wgpu::Backends::VULKAN),
        Some("metal") => Some(wgpu::Backends::METAL),
        Some("gl" | "opengl" | "gles") => Some(wgpu::Backends::GL),
        _ => None,
    })
}

/// A new instance with the backends of `OMP_RENDERER` (headless: no display handle).
pub fn new_instance() -> Result<(wgpu::Instance, wgpu::Backends), RenderDeviceError> {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
    if let Some(b) = backends_from_choice(requested_renderer().as_deref())? {
        desc.backends = b;
    }
    let backends = desc.backends;
    Ok((wgpu::Instance::new(desc), backends))
}

/// Every adapter of the selected backends with its capabilities, in the order wgpu lists them.
pub fn enumerate() -> Result<Vec<(wgpu::Adapter, GpuCaps)>, RenderDeviceError> {
    let (instance, backends) = new_instance()?;
    let adapters = pollster::block_on(instance.enumerate_adapters(backends));
    Ok(adapters
        .into_iter()
        .map(|a| {
            let caps = GpuCaps::from_adapter(&a);
            (a, caps)
        })
        .collect())
}

/// Options of [`RenderDevice::create`].
#[derive(Clone, Debug)]
pub struct DeviceOptions {
    pub power_preference: wgpu::PowerPreference,
    /// Allow a software adapter (lavapipe, WARP) as the only choice; CI smoke renders set it.
    pub allow_software: bool,
    pub want: DeviceWant,
    /// Request `SHADER_F64` when reported by the adapter (used by GPU compute solvers such as `pde::gpu`).
    pub shader_f64: bool,
    pub label: &'static str,
}

impl Default for DeviceOptions {
    fn default() -> Self {
        Self {
            power_preference: wgpu::PowerPreference::HighPerformance,
            allow_software: std::env::var("OMP_RENDER_ALLOW_CPU_ADAPTER").is_ok_and(|v| v.trim() == "1"),
            want: DeviceWant::default(),
            shader_f64: true,
            label: "omp-render",
        }
    }
}

/// Raises compute-relevant limits to the adapter's reported ceilings (without exceeding them) so a single shared
/// device serves both rendering and GPU linear-algebra compute pipelines.
fn apply_compute_limit_union(adapter: &wgpu::Adapter, required: &mut wgpu::Limits) {
    let limits = adapter.limits();
    required.max_buffer_size = limits.max_buffer_size.max(required.max_buffer_size);
    required.max_storage_buffer_binding_size = limits.max_storage_buffer_binding_size.max(required.max_storage_buffer_binding_size);
    required.max_compute_workgroup_storage_size = limits.max_compute_workgroup_storage_size.max(required.max_compute_workgroup_storage_size);
    required.max_compute_invocations_per_workgroup = limits.max_compute_invocations_per_workgroup.max(required.max_compute_invocations_per_workgroup);
    required.max_compute_workgroup_size_x = limits.max_compute_workgroup_size_x.max(required.max_compute_workgroup_size_x);
    required.max_compute_workgroup_size_y = limits.max_compute_workgroup_size_y.max(required.max_compute_workgroup_size_y);
    required.max_compute_workgroup_size_z = limits.max_compute_workgroup_size_z.max(required.max_compute_workgroup_size_z);
    required.max_compute_workgroups_per_dimension = limits.max_compute_workgroups_per_dimension.max(required.max_compute_workgroups_per_dimension);
}

/// A headless device with its capabilities.
pub struct RenderDevice {
    /// The instance the device was created from (`None` for a device shared with the desktop application, see [`RenderDevice::from_shared`]).
    pub instance: Option<wgpu::Instance>,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    /// Capabilities of the adapter (after the environment overrides).
    pub caps: GpuCaps,
    /// What the device was created with (experimental features included).
    pub request: DeviceRequest,
    /// Set when the first device request (with experimental features) failed and the device was created without them.
    pub experimental_error: Option<String>,
    /// Errors reported outside an error scope (wgpu would otherwise panic); drain with [`take_errors`](Self::take_errors).
    errors: Arc<Mutex<Vec<String>>>,
    /// Set by the device-lost callback (driver reset, watchdog, adapter removed).
    lost: Arc<Mutex<Option<String>>>,
}

impl RenderDevice {
    /// Creates a device on the best adapter of the selected backends (`power_preference`), or fails with the reason.
    pub fn create(opts: &DeviceOptions) -> Result<Self, RenderDeviceError> {
        let (instance, _) = new_instance()?;
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: opts.power_preference,
            ..Default::default()
        }))
        .map_err(|e| RenderDeviceError::NoAdapter(e.to_string()))?;
        Self::from_adapter(instance, adapter, opts)
    }

    /// Creates a device on a given adapter (from [`enumerate`]).
    pub fn from_adapter(instance: wgpu::Instance, adapter: wgpu::Adapter, opts: &DeviceOptions) -> Result<Self, RenderDeviceError> {
        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu && !opts.allow_software {
            return Err(RenderDeviceError::Unsuitable(format!(
                "only the software adapter '{}' is available (set OMP_RENDER_ALLOW_CPU_ADAPTER=1 to use it)",
                info.name
            )));
        }
        let caps = GpuCaps::from_adapter(&adapter);
        if caps.hardware_tracing_tier == super::gpu_caps::TracingTier::None {
            return Err(RenderDeviceError::Unsuitable(caps.notes.join("; ")));
        }
        let (mut desc, request) = device_descriptor(&adapter, &caps, opts.want, opts.label);
        let want_f64 = opts.shader_f64 && adapter.features().contains(wgpu::Features::SHADER_F64);
        if want_f64 {
            desc.required_features |= wgpu::Features::SHADER_F64;
        }
        apply_compute_limit_union(&adapter, &mut desc.required_limits);
        // The experimental features (mesh shaders, ray queries) and `SHADER_F64` are optional: when the driver
        // refuses the device with them, fall back cleanly without experimental features (keeping `SHADER_F64` if
        // supported) and, if needed, without `SHADER_F64`.
        let (device, queue, request, experimental_error) = match pollster::block_on(adapter.request_device(&desc)) {
            Ok((d, q)) => (d, q, request, None),
            Err(e) if request.experimental => {
                let plain = DeviceWant { mesh_shaders: false, ray_queries: false, ..opts.want };
                let (mut desc2, request2) = device_descriptor(&adapter, &caps, plain, opts.label);
                if want_f64 {
                    desc2.required_features |= wgpu::Features::SHADER_F64;
                }
                apply_compute_limit_union(&adapter, &mut desc2.required_limits);
                match pollster::block_on(adapter.request_device(&desc2)) {
                    Ok((d, q)) => (d, q, request2, Some(format!("the device request with experimental features failed ({e}); created without them"))),
                    Err(e2) if want_f64 => {
                        desc2.required_features.remove(wgpu::Features::SHADER_F64);
                        match pollster::block_on(adapter.request_device(&desc2)) {
                            Ok((d, q)) => (d, q, request2, Some(format!("the device request with experimental features/f64 failed ({e}; {e2}); created without them"))),
                            Err(e3) => return Err(RenderDeviceError::Device(format!("{e3} (earlier requests failed: {e}; {e2})"))),
                        }
                    }
                    Err(e2) => return Err(RenderDeviceError::Device(format!("{e2} (the request with experimental features failed first: {e})"))),
                }
            }
            Err(e) if want_f64 => {
                desc.required_features.remove(wgpu::Features::SHADER_F64);
                match pollster::block_on(adapter.request_device(&desc)) {
                    Ok((d, q)) => (d, q, request, None),
                    Err(e2) => return Err(RenderDeviceError::Device(format!("{e2} (the request with SHADER_F64 failed first: {e})"))),
                }
            }
            Err(e) => return Err(RenderDeviceError::Device(e.to_string())),
        };
        let errors: Arc<Mutex<Vec<String>>> = Arc::default();
        let sink = errors.clone();
        device.on_uncaptured_error(Arc::new(move |e: wgpu::Error| {
            if let Ok(mut v) = sink.lock() {
                v.push(e.to_string());
            }
        }));
        let lost: Arc<Mutex<Option<String>>> = Arc::default();
        let lost_sink = lost.clone();
        device.set_device_lost_callback(move |reason, msg| {
            if let Ok(mut l) = lost_sink.lock() {
                *l = Some(format!("{reason:?}: {msg}"));
            }
        });
        Ok(Self { instance: Some(instance), adapter, device, queue, caps, request, experimental_error, errors, lost })
    }

    /// Wraps the device of the desktop application (egui-wgpu) for the renderer: no device is created and no error or device-lost
    /// handler is installed (the application owns them), so [`take_errors`](Self::take_errors) stays empty and [`lost`](Self::lost) `None`.
    /// What the device was created with is read back from it (`request`), so ray queries, mesh shaders and timestamps are used only when
    /// the application asked for them; the adapter's capabilities are as for a headless device.
    pub fn from_shared(adapter: &wgpu::Adapter, device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let caps = GpuCaps::from_adapter(adapter);
        let features = device.features();
        let limits = device.limits();
        let request = DeviceRequest {
            mesh_shaders: features.contains(wgpu::Features::EXPERIMENTAL_MESH_SHADER),
            mesh_shader_points: features.contains(wgpu::Features::EXPERIMENTAL_MESH_SHADER_POINTS),
            ray_queries: features.contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY),
            passthrough_shaders: features.contains(wgpu::Features::PASSTHROUGH_SHADERS),
            timestamps: features.contains(wgpu::Features::TIMESTAMP_QUERY),
            max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size,
            max_storage_buffers_per_shader_stage: limits.max_storage_buffers_per_shader_stage,
            experimental: features.intersects(wgpu::Features::all_experimental_mask()),
        };
        Self { instance: None, adapter: adapter.clone(), device: device.clone(), queue: queue.clone(), caps, request, experimental_error: None, errors: Arc::default(), lost: Arc::default() }
    }

    /// Errors reported by the device since the last call.
    pub fn take_errors(&self) -> Vec<String> {
        self.errors.lock().map(|mut v| std::mem::take(&mut *v)).unwrap_or_default()
    }

    /// Why the device was lost (`None` while it works).
    pub fn lost(&self) -> Option<String> {
        self.lost.lock().ok().and_then(|l| l.clone())
    }

    /// Waits for all submitted work. A poll error is recorded with the device errors ([`take_errors`](Self::take_errors)), so a
    /// render that could not finish does not return an image.
    pub fn wait(&self) {
        if let Err(e) = self.device.poll(wgpu::PollType::wait_indefinitely())
            && let Ok(mut v) = self.errors.lock()
        {
            v.push(format!("poll: {e}"));
        }
    }

    /// `true` when the device was created with `wgpu::Features::SHADER_F64`.
    pub fn has_f64(&self) -> bool {
        self.device.features().contains(wgpu::Features::SHADER_F64)
    }

    /// `true` when the device was created with `wgpu::Features::EXPERIMENTAL_MESH_SHADER`.
    pub fn has_mesh_shader(&self) -> bool {
        self.request.mesh_shaders
    }

    /// `true` when the device was created with `wgpu::Features::EXPERIMENTAL_RAY_QUERY`.
    pub fn has_ray_query(&self) -> bool {
        self.request.ray_queries
    }

    /// Adapter metadata for this device.
    pub fn adapter_info(&self) -> wgpu::AdapterInfo {
        self.adapter.get_info()
    }

    /// Active limits of this device.
    pub fn limits(&self) -> wgpu::Limits {
        self.device.limits()
    }
}

/// Returns the process-wide shared compute + render GPU device, creating it lazily on first use.
///
/// Requests the union of optional features supported by the adapter (`SHADER_F64`, `TIMESTAMP_QUERY`,
/// `EXPERIMENTAL_MESH_SHADER`, `EXPERIMENTAL_RAY_QUERY`, and passthrough shaders when applicable) together with
/// the union of render and compute limits so `render::pt`, `render::raster`, and `pde::gpu::native` share one
/// in-process `wgpu::Device` and `wgpu::Queue`.
///
/// Failures (no adapter, `OMP_RENDERER=glow`, or disallowed software adapter) are not cached and return `Err`
/// cleanly without panicking. If a previously created device is reported lost, the next call creates a fresh one.
pub fn shared_device() -> Result<Arc<RenderDevice>, RenderDeviceError> {
    let allow_software = std::env::var("OMP_RENDER_ALLOW_CPU_ADAPTER").is_ok_and(|v| v.trim() == "1");
    shared_device_with_software(allow_software)
}

/// Same as [`shared_device`], with an explicit software-adapter allowance (used by `pde::gpu::native` when
/// `OMP_PDE_GPU_ALLOW_CPU_ADAPTER=1` is set independently of `OMP_RENDER_ALLOW_CPU_ADAPTER`).
pub fn shared_device_with_software(allow_software: bool) -> Result<Arc<RenderDevice>, RenderDeviceError> {
    static SHARED: Mutex<Option<Arc<RenderDevice>>> = Mutex::new(None);
    let mut slot = SHARED.lock().unwrap_or_else(|p| {
        SHARED.clear_poison();
        let mut g = p.into_inner();
        *g = None;
        g
    });
    if let Some(rd) = slot.as_ref()
        && rd.lost().is_none()
    {
        let info = rd.adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu && !allow_software {
            return Err(RenderDeviceError::Unsuitable(format!(
                "only the software adapter '{}' is available (set OMP_RENDER_ALLOW_CPU_ADAPTER=1 to use it)",
                info.name
            )));
        }
        return Ok(rd.clone());
    }
    let opts = DeviceOptions {
        allow_software,
        want: DeviceWant { mesh_shaders: true, ray_queries: true, timestamps: true },
        shader_f64: true,
        label: "omp-shared-gpu",
        ..Default::default()
    };
    let rd = Arc::new(RenderDevice::create(&opts)?);
    *slot = Some(rd.clone());
    Ok(rd)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_device_reuses_single_instance() {
        let first = shared_device();
        let second = shared_device();
        match (first, second) {
            (Ok(d1), Ok(d2)) => {
                assert!(Arc::ptr_eq(&d1, &d2), "shared_device() must return the exact same Arc<RenderDevice>");
                let i1 = d1.adapter_info();
                let i2 = d2.adapter_info();
                assert_eq!(i1.name, i2.name);
                assert_eq!(i1.backend, i2.backend);
                assert_eq!(i1.vendor, i2.vendor);
                assert_eq!(i1.device, i2.device);
                assert_eq!(i1.device_type, i2.device_type);
                assert_eq!(d1.device.features(), d2.device.features());
                assert_eq!(d1.limits(), d2.limits());
            }
            (Err(_), Err(_)) => {
                // Headless / no-GPU machine: clean error without panicking.
            }
            (Ok(_), Err(e)) => panic!("first shared_device() succeeded but second failed: {e}"),
            (Err(e), Ok(_)) => panic!("first shared_device() failed ({e}) but second succeeded"),
        }
    }
}
