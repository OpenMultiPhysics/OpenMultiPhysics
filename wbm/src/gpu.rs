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

use eframe::NativeOptions;
use eframe::egui_wgpu::WgpuSetup;
use eframe::wgpu::{Backend, Backends, DeviceType};
use std::sync::Arc;

/// The renderer the user asked for through the environment, lower case.
fn requested() -> Option<String> {
    ["OMP_RENDERER", "WBM_RENDERER"].iter().find_map(|k| std::env::var(k).ok()).map(|s| s.trim().to_lowercase()).filter(|s| !s.is_empty())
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
