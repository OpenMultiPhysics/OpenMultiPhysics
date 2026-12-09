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
    pub label: &'static str,
}

impl Default for DeviceOptions {
    fn default() -> Self {
        Self {
            power_preference: wgpu::PowerPreference::HighPerformance,
            allow_software: std::env::var("OMP_RENDER_ALLOW_CPU_ADAPTER").is_ok_and(|v| v.trim() == "1"),
            want: DeviceWant::default(),
            label: "omp-render",
        }
    }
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
        let (desc, request) = device_descriptor(&adapter, &caps, opts.want, opts.label);
        // The experimental features (mesh shaders, ray queries) are optional: when the driver refuses the device with them, the
        // device is requested again without them (the compute tiers need none).
        let (device, queue, request, experimental_error) = match pollster::block_on(adapter.request_device(&desc)) {
            Ok((d, q)) => (d, q, request, None),
            Err(e) if request.experimental => {
                let plain = DeviceWant { mesh_shaders: false, ray_queries: false, ..opts.want };
                let (desc2, request2) = device_descriptor(&adapter, &caps, plain, opts.label);
                match pollster::block_on(adapter.request_device(&desc2)) {
                    Ok((d, q)) => (d, q, request2, Some(format!("the device request with experimental features failed ({e}); created without them"))),
                    Err(e2) => return Err(RenderDeviceError::Device(format!("{e2} (the request with experimental features failed first: {e})"))),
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
}
