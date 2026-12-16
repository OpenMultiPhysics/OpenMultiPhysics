//! Graphics backend selection of the desktop applications (shared by the WBM application and
//! OpenMultiPhysics).
//!
//! eframe renders with wgpu (Vulkan, DX12 or Metal; OpenGL as the last resort) or, as a runtime
//! alternative, with glow (OpenGL). On Windows the Vulkan path is the one wgpu tries first when an
//! adapter is available through several APIs, and it is the one that flickers / shows black frames
//! on many setups (hybrid Intel + NVIDIA laptops, Vulkan overlay layers, undecorated windows being
//! resized). Windows therefore prefers DX12 and falls back to the others.
//!
//! `OMP_RENDERER` (or `WBM_RENDERER`) overrides the default: `wgpu` / `auto` (the platform
//! default), `dx12`, `vulkan`, `metal`, `gl` (wgpu on that API only) or `glow` (the OpenGL
//! renderer of eframe). Setting wgpu's own `WGPU_BACKEND` is honoured as well.
//!
//! Optional hardware features: the device request asks for the experimental mesh shaders (`EXPERIMENTAL_MESH_SHADER`,
//! `EXPERIMENTAL_MESH_SHADER_POINTS`) and hardware ray queries (`EXPERIMENTAL_RAY_QUERY`) only when the adapter reports them, so
//! an adapter without them gets the request it always had. `OMP_RENDER_NO_MS=1` and `OMP_RENDER_NO_RQ=1` leave them out. The
//! experimental token is set only when one of them is requested. OpenMultiPhysics replaces the descriptor by the one of its
//! renderer (`render::gpu_caps::device_descriptor`), which also checks the limits the geometry and tracing paths need.

use eframe::NativeOptions;
use eframe::egui_wgpu::WgpuSetup;
use eframe::wgpu::{self, Backend, Backends, DeviceType};
use std::sync::Arc;

/// The renderer the user asked for through the environment, lower case.
fn requested() -> Option<String> {
    ["OMP_RENDERER", "WBM_RENDERER"]
        .iter()
        .find_map(|k| std::env::var(k).ok())
        .map(|s| s.trim().to_lowercase())
        .filter(|s| !s.is_empty())
}

fn env_on(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
}

/// Adds the optional experimental hardware features that `adapter` reports to `desc` (mesh shaders with the adapter's mesh limits,
/// ray queries with the acceleration structure limits). Nothing is added for an adapter that reports none of them.
pub fn add_hardware_features(adapter: &wgpu::Adapter, desc: &mut wgpu::DeviceDescriptor<'static>) {
    let have = adapter.features();
    let limits = adapter.limits();
    let mut add = wgpu::Features::empty();
    if have.contains(wgpu::Features::EXPERIMENTAL_MESH_SHADER) && !env_on("OMP_RENDER_NO_MS") {
        add |= wgpu::Features::EXPERIMENTAL_MESH_SHADER;
        if have.contains(wgpu::Features::EXPERIMENTAL_MESH_SHADER_POINTS) {
            add |= wgpu::Features::EXPERIMENTAL_MESH_SHADER_POINTS;
        }
        let (r, l) = (&mut desc.required_limits, &limits);
        r.max_task_workgroup_total_count = l.max_task_workgroup_total_count;
        r.max_task_workgroups_per_dimension = l.max_task_workgroups_per_dimension;
        r.max_mesh_workgroup_total_count = l.max_mesh_workgroup_total_count;
        r.max_mesh_workgroups_per_dimension = l.max_mesh_workgroups_per_dimension;
        r.max_task_invocations_per_workgroup = l.max_task_invocations_per_workgroup;
        r.max_task_invocations_per_dimension = l.max_task_invocations_per_dimension;
        r.max_mesh_invocations_per_workgroup = l.max_mesh_invocations_per_workgroup;
        r.max_mesh_invocations_per_dimension = l.max_mesh_invocations_per_dimension;
        r.max_task_payload_size = l.max_task_payload_size;
        r.max_mesh_output_vertices = l.max_mesh_output_vertices;
        r.max_mesh_output_primitives = l.max_mesh_output_primitives;
        r.max_mesh_output_layers = l.max_mesh_output_layers;
        r.max_mesh_multiview_view_count = l.max_mesh_multiview_view_count;
    }
    if have.contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY) && !env_on("OMP_RENDER_NO_RQ") {
        add |= wgpu::Features::EXPERIMENTAL_RAY_QUERY;
        desc.required_limits = desc.required_limits.clone().using_acceleration_structure_values(limits);
    }
    if add.is_empty() {
        return;
    }
    desc.required_features |= add;
    // SAFETY (the contract of the token): experimental features may contain bugs that show as undefined behavior. They are
    // requested only on adapters that report them, only for renderer paths that each have a compute fallback, and the two
    // environment variables above switch them off.
    desc.experimental_features = unsafe { wgpu::ExperimentalFeatures::enabled() };
}

/// Applies the renderer policy to `options` (graphics backend only; everything else is kept).
pub fn configure(mut options: NativeOptions) -> NativeOptions {
    let choice = requested();
    let explicit = choice.as_deref().filter(|c| !matches!(*c, "wgpu" | "auto" | "default"));
    if explicit == Some("glow") {
        options.renderer = eframe::Renderer::Glow;
        return options;
    }
    options.renderer = eframe::Renderer::Wgpu;
    let only = match explicit {
        Some("dx12" | "d3d12") => Some(Backends::DX12),
        Some("vulkan" | "vk") => Some(Backends::VULKAN),
        Some("metal") => Some(Backends::METAL),
        Some("gl" | "opengl" | "gles") => Some(Backends::GL),
        _ => None,
    };
    if let WgpuSetup::CreateNew(setup) = &mut options.wgpu_options.wgpu_setup {
        // the device request of eframe plus the optional hardware features the adapter reports
        let base = setup.device_descriptor.clone();
        setup.device_descriptor = Arc::new(move |adapter| {
            let mut desc = (*base)(adapter);
            add_hardware_features(adapter, &mut desc);
            desc
        });
        if let Some(b) = only {
            setup.instance_descriptor.backends = b;
        } else if cfg!(windows) && std::env::var_os("WGPU_BACKEND").is_none() {
            // all APIs stay available, but a DX12 adapter wins over the same GPU through Vulkan / GL
            setup.native_adapter_selector = Some(Arc::new(|adapters, surface| {
                adapters
                    .iter()
                    .filter(|a| surface.is_none_or(|s| a.is_surface_supported(s)))
                    .max_by_key(|a| {
                        let i = a.get_info();
                        let api = match i.backend {
                            Backend::Dx12 => 3,
                            Backend::Vulkan => 2,
                            _ => 1,
                        };
                        let kind = match i.device_type {
                            DeviceType::DiscreteGpu => 4,
                            DeviceType::IntegratedGpu => 3,
                            DeviceType::VirtualGpu => 2,
                            DeviceType::Other => 1,
                            DeviceType::Cpu => 0,
                        };
                        // the software rasterizer (WARP) is only used when nothing else works
                        (kind > 0, api, kind)
                    })
                    .cloned()
                    .ok_or_else(|| "no graphics adapter can present to the window".to_string())
            }));
        }
    }
    options
}
